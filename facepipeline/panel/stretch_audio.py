"""
Plays audio faster or slower WITHOUT changing its pitch (time-stretching, as video players do), for the panel's
playback speed. Uses audiotsm's WSOLA: the sound is cut into short overlapping slices that are spaced further
apart (slower) or closer together (faster), each slice keeping its own vibrations, so the pitch stays the same.

The stretching streams: a worker thread stretches a little ahead while the sound already plays, so playback
starts almost at once even on a long take. Only the sound sent to the speakers is changed; the take's audio is
never touched.
"""

import threading
import time

import numpy as np

try:
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader
    HAVE_AUDIOTSM = True
except Exception:  # not installed: the panel falls back to tape-style speed (pitch changes)
    HAVE_AUDIOTSM = False

PRIME_SECONDS = 0.3   # stretched sound ready before playback starts, so it never runs dry at the start


class _ChunkWriter:
    """An audiotsm writer that hands each stretched piece to a list the sound card reads from."""

    def __init__(self, channels, sink):
        self.channels = channels
        self._sink = sink

    def write(self, buffer):
        if buffer.shape[1]:
            # a real copy: audiotsm reuses this buffer for the next piece
            self._sink(np.array(buffer.T, dtype=np.float32, order="C", copy=True))  # (frames, channels)
        return buffer.shape[1]


class StretchPlayer:
    """Plays `samples` (1-D, or frames x channels) at `speed` with the pitch kept.

    on_started(): called (from the worker thread) the moment the sound actually starts, so the panel can start
    its playback clock at that instant and stay in step with what is heard."""

    def __init__(self, samples, sr, speed, on_started=None):
        import sounddevice as sd
        self._sd = sd
        data = np.asarray(samples, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, np.newaxis]
        self.channels = data.shape[1]
        self.sr = sr
        self._input = data.T.copy()  # audiotsm wants (channels, frames)
        self._speed = float(speed)
        self._on_started = on_started
        self._chunks, self._pos = [], 0     # stretched pieces waiting to be played; read offset in the first one
        self._buffered = 0
        self._lock = threading.Lock()
        self._done = False                  # all of the take has been stretched
        self._stop = threading.Event()
        self._stream = None
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    # ---- the worker: stretch ahead, start the sound card once a little is ready
    def _sink(self, piece):
        with self._lock:
            self._chunks.append(piece)
            self._buffered += len(piece)

    def _work(self):
        try:
            tsm = wsola(channels=self.channels, speed=self._speed)
            reader = ArrayReader(self._input)
            writer = _ChunkWriter(self.channels, self._sink)
            finished = False
            started = False
            while not (finished and reader.empty):
                if self._stop.is_set():
                    return
                tsm.read_from(reader)
                _, finished = tsm.write_to(writer)
                if not started and self._buffered >= PRIME_SECONDS * self.sr:
                    started = self._start_stream()
                # stay a few seconds ahead of what is being heard, no further (keeps memory and CPU low)
                while started and self._buffered > 6 * self.sr and not self._stop.is_set():
                    time.sleep(0.05)
            finished = False
            while not finished:
                _, finished = tsm.flush_to(writer)
            if not started:
                self._start_stream()
        except Exception as e:
            print(f"[warn] time-stretched playback stopped: {e}")
        finally:
            self._done = True

    def _start_stream(self):
        if self._stop.is_set():
            return False
        self._stream = self._sd.OutputStream(samplerate=self.sr, channels=self.channels, dtype="float32",
                                             callback=self._callback)
        self._stream.start()
        if self._on_started:
            self._on_started()
        return True

    # ---- the sound card asks for the next `frames` samples
    def _callback(self, outdata, frames, time_info, status):
        got = 0
        with self._lock:
            while got < frames and self._chunks:
                piece = self._chunks[0]
                n = min(frames - got, len(piece) - self._pos)
                outdata[got:got + n] = piece[self._pos:self._pos + n]
                got += n
                self._pos += n
                self._buffered -= n
                if self._pos >= len(piece):
                    self._chunks.pop(0)
                    self._pos = 0
        if got < frames:
            outdata[got:] = 0  # not stretched yet (rare) or the end of the take: silence
            if self._done and not self._chunks:
                raise self._sd.CallbackStop

    def stop(self):
        self._stop.set()
        s = self._stream
        if s is not None:
            try:
                s.abort()
                s.close()
            except Exception:
                pass
