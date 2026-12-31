"""
Personalized model (KNN): voice + emotion -> the 52 face blendshapes.

Input per audio window (27 numbers): the 25 openSMILE features + the emotion
(valence, arousal). For training the emotion is the practitioner's CORRECTED
curve (the saved emotion keyframes); at inference it will come from the trust
model. Output per window: the 52 blendshape values (0..1).

A first, smaller KNN (EmotionKNN) learns the practitioner's corrections to the voice-emotion guess:
inputs the same 25 voice features + the speech-emotion model's raw (valence, arousal) guess,
output the corrected (valence, arousal). At inference (audio only) it supplies the emotion that the
face KNN then uses, so no hand-corrected emotion is needed.

Training data is built one take at a time from its .faceanim manifest. Only
takes with saved emotion corrections are used - a take whose emotion was never
saved is skipped (with a reason) rather than silently trained on the raw guess.

KNN has no real "training": fit() stores the standardized rows. predict()
averages the faces of the k nearest stored windows (closer ones count more).
"""

import os
from dataclasses import dataclass, field

import numpy as np

from ..config import HEAD_NAMES, load_settings
from ..emotion.speech_emotion import VA_MAP
from ..io import (load_audio_features_csv, load_emotion_csv, load_facs_csv, load_keyframes_json,
                  load_project_file, load_va_curve_csv)
from ..lipsync import rhubarb

EMOTION_DIMS = 2  # valence, arousal
MIN_LOUDNESS = 0.02  # a take whose loudest window is below this is treated as silent audio and skipped
SHAPES = list("ABCDEFGHX")  # Rhubarb mouth shapes


def rhubarb_window_features(cues, start, end):
    """Fraction of the window [start, end) that Rhubarb spent in each mouth shape (9 numbers, sums to ~1)."""
    out = np.zeros(len(SHAPES))
    for c in cues:
        ov = min(end, c["end"]) - max(start, c["start"])
        if ov > 0 and c["value"] in SHAPES:
            out[SHAPES.index(c["value"])] += ov
    total = end - start
    return out / total if total > 0 else out


def blend_rhubarb_into_frames(face_names, ft, fvals, keyframes, cues):
    """Per frame: mouth blendshapes = (1-s)*face + s*rhubarb, s = the keyframe-interpolated strength."""
    idx = {n: face_names.index(n) for n in rhubarb.MOUTH_NAMES if n in face_names}
    out = fvals.copy()
    for i, t in enumerate(ft):
        s = rhubarb.strength_at(keyframes, float(t))
        if s <= 0:
            continue
        rh = rhubarb.mouth_at(cues, float(t))
        for n, j in idx.items():
            out[i, j] = (1 - s) * out[i, j] + s * rh.get(n, 0.0)
    return out


def text_va_for_spans(rows, spans):
    """Text-emotion (v, a) per audio window. rows: the word-level text-emotion rows ({"start_s","end_s","v","a",
    "confidence"}); spans: [(start, end), ...]. Each word's reading counts in proportion to how long it overlaps the
    window and to its confidence (a word with no emotional charge has confidence 0, so it pulls toward neutral).
    A window with no words, or no rows at all, gives (0, 0) = no text information."""
    out = np.zeros((len(spans), 2))
    if not rows:
        return out
    for i, (s0, e0) in enumerate(spans):
        num, tot = np.zeros(2), 0.0
        for r in rows:
            r0 = r.get("start_s", r.get("t", 0.0))
            r1 = r.get("end_s", r0)
            ov = min(e0, r1) - max(s0, r0)
            if ov > 0:
                num += ov * r.get("confidence", 1.0) * np.array([r["v"], r["a"]])
                tot += ov
        if tot > 0:
            out[i] = num / tot
    return np.clip(out, -1.0, 1.0)


# --------------------------------------------------------------- time context
CONTEXT_WEIGHT = 0.5  # how much each earlier window counts in the distance/kernel, next to the current one (1.0)
FIT_MAX_ROWS = {"gp": 1500, "face_gp": 1500, "pca_krr": 3000}  # Gaussian process / kernel ridge cost grows fast with rows: subsample


def expand_context(X, k):
    """Time context: each window's voice features followed by those of the k windows before it (the first
    windows repeat their own, as there is nothing before them). Looks only backwards, so it also works live.
    X: windows x features, in time order, one take. k = 0 returns X unchanged."""
    X = np.asarray(X, dtype=float)
    k = int(k or 0)
    if k <= 0 or len(X) == 0:
        return X
    parts = [X]
    for j in range(1, k + 1):
        parts.append(np.vstack([np.repeat(X[:1], min(j, len(X)), axis=0), X[:-j]])[:len(X)])
    return np.hstack(parts)


def prepare_audio(model, X_seq):
    """Voice features of a take (time order) -> what this model was trained on (adds its time context)."""
    return expand_context(X_seq, getattr(model, "context", 0))


def _context_weights(n_cols, n_base):
    """1.0 for the current window's columns, CONTEXT_WEIGHT for each earlier window's."""
    w = np.full(n_cols, CONTEXT_WEIGHT)
    w[:n_base] = 1.0
    return w


def _even_subsample(n, max_rows):
    return np.arange(n) if n <= max_rows else np.linspace(0, n - 1, max_rows).round().astype(int)


# --------------------------------------------------------------- data building
def emotion_at(keyframes, t):
    """Linear interpolation of the corrected (v, a) keyframes at time t; clamps outside the range."""
    keyframes = sorted(keyframes, key=lambda k: k["t"])  # np.interp needs ascending times
    ts = [k["t"] for k in keyframes]
    return (float(np.interp(t, ts, [k["v"] for k in keyframes])),
            float(np.interp(t, ts, [k["a"] for k in keyframes])))


def _face_curves_for_target(manifest):
    """The take's blendshape curves: the edited file if it holds blendshapes (an old edited
    OpenFace AU file is ignored), else the raw blendshapes CSV. Returns (names, curves) or None."""
    edits = manifest.get("edits", {})
    candidates = [edits.get("blendshapes_edited_csv"), edits.get("facs_edited_csv"), manifest.get("blendshapes_csv")]
    for path in candidates:
        if path and os.path.exists(path):
            names, curves = load_facs_csv(path)
            if "jawOpen" in names:
                return names, curves
    return None


def build_take_table(project_path, rhubarb_input=False, blend_targets=False):
    """
    One take -> (X_audio, emotion, Y, audio_names, face_names, times), or (None, reason) if it
    can't be used. Rows are audio windows; Y is the mean of the blendshape frames inside each
    window (windows with no tracked frames are dropped).
    """
    manifest = load_project_file(project_path)
    name = manifest.get("name", os.path.basename(str(project_path)))

    kf_path = manifest.get("edits", {}).get("emotion_keyframes_json")
    if not kf_path or not os.path.exists(kf_path):
        return None, f"{name}: no saved emotion corrections (<name>_emotion_keyframes.json)"
    keyframes = load_keyframes_json(kf_path)
    if not keyframes:
        return None, f"{name}: emotion keyframes file is empty"
    ser_path = manifest.get("emotion_csv")
    if not ser_path or not os.path.exists(ser_path):
        return None, f"{name}: no voice-emotion CSV ({name}_emotion_curve.csv)"
    ser_keyframes = load_emotion_csv(ser_path)
    if not ser_keyframes:
        return None, f"{name}: voice-emotion CSV is empty"
    af_path = manifest.get("audio_features_csv")
    if not af_path or not os.path.exists(af_path):
        return None, f"{name}: no audio features CSV"
    face = _face_curves_for_target(manifest)
    if face is None:
        return None, f"{name}: no blendshape data (run scripts/extract_blendshapes.py)"

    cues = None
    if rhubarb_input or blend_targets:
        rh_path = os.path.join(os.path.dirname(os.path.abspath(af_path)), f"{name}_rhubarb.json")
        if os.path.exists(rh_path):
            cues = rhubarb.load_cues(rh_path)
        elif rhubarb_input:
            return None, f"{name}: no Rhubarb file ({name}_rhubarb.json) - press Run Rhubarb in the panel"

    text_rows = []
    tx_path = manifest.get("text_emotion_csv")
    if tx_path and os.path.exists(tx_path):
        text_rows = load_va_curve_csv(tx_path)  # optional: a take without it just has no text information

    audio_names, windows = load_audio_features_csv(af_path)
    loud = [n for n in audio_names if n.lower().startswith("loudness")]
    if loud and max(w["features"][loud[0]] for w in windows) < MIN_LOUDNESS:
        return None, f"{name}: the audio is silent (loudest window {max(w['features'][loud[0]] for w in windows):.4f}) - re-record"
    face_names, curves = face
    if not all(h in face_names for h in HEAD_NAMES):
        return None, f"{name}: no head-pose data - re-run scripts/extract_blendshapes.py on this take"
    ft = np.array([p[0] for p in curves[face_names[0]]])
    fvals = np.array([[p[1] for p in curves[n]] for n in face_names]).T  # frames x 52

    if blend_targets and cues:
        fvals = blend_rhubarb_into_frames(face_names, ft, fvals, keyframes, cues)

    X, E, Y, T, R, S, Tx = [], [], [], [], [], [], []
    for w in windows:
        in_win = (ft >= w["start_s"]) & (ft < w["end_s"])
        if not in_win.any():
            continue
        mid = (w["start_s"] + w["end_s"]) / 2
        X.append([w["features"][n] for n in audio_names])
        E.append(emotion_at(keyframes, mid))
        S.append(emotion_at(ser_keyframes, mid))
        Tx.append(text_va_for_spans(text_rows, [(w["start_s"], w["end_s"])])[0])
        Y.append(fvals[in_win].mean(axis=0))
        T.append(mid)
        R.append(rhubarb_window_features(cues, w["start_s"], w["end_s"]) if cues else np.zeros(len(SHAPES)))
    if not X:
        return None, f"{name}: no audio window overlaps tracked face frames"
    win = round(windows[0]["end_s"] - windows[0]["start_s"], 3)
    hop = round(windows[1]["start_s"] - windows[0]["start_s"], 3) if len(windows) > 1 else win
    meta = {"window": win, "hop": hop}
    meta["text_rows"] = len(text_rows)
    return (np.array(X), np.array(E), np.array(Y), audio_names, face_names, np.array(T), np.array(R),
            np.array(S), meta, np.array(Tx)), None


# ----------------------------------------------------------------------- model
def _smooth(pred, n):
    """Moving average over n consecutive windows (edge-padded)."""
    if n > 1 and len(pred) >= n:
        kernel = np.ones(n) / n
        padded = np.pad(pred, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
        pred = np.stack([np.convolve(padded[:, j], kernel, mode="valid")
                         for j in range(pred.shape[1])], axis=1)
    return pred



def _fit_gp(F, Y, max_rows):
    """Gaussian process regression (constant x RBF + white noise) on up to max_rows evenly spread rows.
    The reach (length scale) starts at the typical distance between windows and may not shrink below a quarter
    of it. Without that floor the fit can settle on "everything is noise": a reach far smaller than any gap
    between windows, so every new window looks unlike all training windows and the prediction is just the
    training average - a constant."""
    from scipy.spatial.distance import pdist
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    idx = _even_subsample(len(F), max_rows)
    med = float(np.median(pdist(F[_even_subsample(len(F), 500)]))) or 1.0
    kernel = ConstantKernel(0.3, (1e-2, 10.0)) * RBF(length_scale=med, length_scale_bounds=(0.25 * med, 20 * med)) \
        + WhiteKernel(0.05, (1e-4, 1.0))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0,
                                    random_state=0).fit(F[idx], Y[idx])

def gp_unfamiliarity(gp, F):
    """How unfamiliar each row of F is to a fitted Gaussian process, 0..1: the share of the GP's prior spread
    that its training windows leave unexplained (0 = right on top of training windows, 1 = unlike all of them).
    Depends only on the inputs, not on what the model predicts. None if gp isn't a fitted GP of _fit_gp's kind."""
    from scipy.linalg import cho_solve
    k = getattr(gp, "kernel_", None)
    if k is None or not hasattr(k, "k1") or not hasattr(gp, "L_"):
        return None
    signal = k.k1                                   # constant x RBF, without the noise term
    Ks = signal(F, gp.X_train_)
    v = cho_solve((gp.L_, True), Ks.T)
    prior = signal.diag(F)
    var = prior - np.einsum("ij,ji->i", Ks, v)
    return np.sqrt(np.clip(var / np.maximum(prior, 1e-12), 0.0, 1.0))


class EmotionKNN:
    """Voice features + the speech-emotion model's raw (v, a) guess + (optionally) the text-emotion (v, a) of the
    words in the window -> the practitioner's corrected (v, a). The text is a small nudge (text_weight), far below
    the speech-emotion weight; windows with no text information carry (0, 0)."""

    KINDS = {"knn": "KNN", "gp": "Gaussian process"}

    def __init__(self, n_neighbors=5, ser_weight=3.0, text_weight=0.5, smooth_windows=3, kind="knn", context=0,
                 n_base=None):
        self.n_neighbors, self.ser_weight, self.smooth_windows = n_neighbors, ser_weight, smooth_windows
        self.text_weight = text_weight
        self.use_text = False
        self.kind = kind if kind in self.KINDS else "knn"
        self.context = int(context or 0)
        self.n_base = n_base  # voice features per window before the time context is added

    def _features(self, X_audio, ser, text=None):
        # ser and text are already on the fixed -1..1 scale, so they are not standardized (see PersonalizedKNN).
        z = (X_audio - self._mu) / self._sd
        if getattr(self, "_col_w", None) is not None:
            z = z * self._col_w
        parts = [z, self.ser_weight * ser]
        if getattr(self, "use_text", False):  # models saved before the text input have no such columns
            if text is None:
                text = np.zeros_like(ser)
            parts.append(self.text_weight * text)
        return np.hstack(parts)

    def fit(self, X_audio, ser, corrected, text=None):
        from sklearn.neighbors import KNeighborsRegressor
        self.use_text = text is not None
        self._mu, self._sd = X_audio.mean(0), X_audio.std(0)
        self._sd[self._sd == 0] = 1.0
        self._col_w = _context_weights(X_audio.shape[1], self.n_base or X_audio.shape[1])
        F = self._features(X_audio, ser, text)
        if getattr(self, "kind", "knn") == "gp":
            self._knn = _fit_gp(F, corrected, FIT_MAX_ROWS["gp"])
        else:
            self._knn = KNeighborsRegressor(n_neighbors=max(1, min(self.n_neighbors, len(X_audio))),
                                            weights="distance")
            self._knn.fit(F, corrected)
        return self

    def predict(self, X_audio, ser, text=None):
        pred = np.clip(self._knn.predict(self._features(X_audio, ser, text)), -1.0, 1.0)
        return _smooth(pred, self.smooth_windows)

    def unfamiliar(self, X_audio, ser, text=None):
        """0..1 per window, how unlike the training windows each one is - only for the GP (else None)."""
        if getattr(self, "kind", "knn") != "gp":
            return None
        return gp_unfamiliarity(self._knn, self._features(X_audio, ser, text))

    def label(self):
        return self.KINDS.get(getattr(self, "kind", "knn"), "KNN")


def nearest_label(v, a):
    """Closest named emotion (from VA_MAP) to a (v, a) point - just for readable display."""
    return min(VA_MAP, key=lambda k: (VA_MAP[k][0] - v) ** 2 + (VA_MAP[k][1] - a) ** 2)


def emotion_keyframes_for_audio(model, audio_features_csv, voice_keyframes, text_rows=None):
    """Audio-only emotion guess from the trained emotion KNN, as panel keyframes ({"t","v","a",...}).
    Returns [] if the model has no emotion KNN or the inputs don't match."""
    if model is None or getattr(model, "emotion_model", None) is None or not voice_keyframes:
        return []
    names, windows = load_audio_features_csv(audio_features_csv)
    if not windows or any(n not in names for n in model.audio_names):
        return []
    X = prepare_audio(model, [[w["features"][n] for n in model.audio_names] for w in windows])
    mids = [(w["start_s"] + w["end_s"]) / 2 for w in windows]
    S = np.array([emotion_at(voice_keyframes, m) for m in mids])
    Tx = text_va_for_spans(text_rows, [(w["start_s"], w["end_s"]) for w in windows])
    P = model.emotion_model.predict(X, S, Tx)
    U = model.emotion_model.unfamiliar(X, S, Tx) if hasattr(model.emotion_model, "unfamiliar") else None
    out = [{"t": float(m), "v": float(p[0]), "a": float(p[1]), "label": nearest_label(p[0], p[1]),
            "confidence": 1.0, "source": "knn"} for m, p in zip(mids, P)]
    if U is not None:  # GP only: how unfamiliar each window is (shown in the panel's Difference row)
        for k, u in zip(out, U):
            k["unfamiliar"] = float(u)
    return out

@dataclass
class PersonalizedKNN:
    n_neighbors: int = 5
    weights: str = "distance"
    emotion_weight: float = 3.0  # multiplier on the (standardized) emotion columns
    smooth_windows: int = 3      # moving-average width over consecutive predicted windows
    rhubarb_weight: float = 1.0  # multiplier on the 9 Rhubarb mouth-shape columns
    use_rhubarb: bool = False    # set by fit() when Rhubarb features are supplied
    emotion_model: object = None  # EmotionKNN, attached by train_from_projects
    meta: dict = field(default_factory=dict)  # trained_at, takes, windows, window/hop seconds (set by train_from_projects)
    audio_names: list = field(default_factory=list)
    face_names: list = field(default_factory=list)
    kind: str = "knn"            # "knn", "gp" (Gaussian process), or the old "pca_krr" (PCA + kernel ridge)
    context: int = 0             # time context: earlier windows added to each window's voice features
    pca_components: int = 10
    krr_alpha: float = 0.5

    # "pca_krr" is no longer offered in Settings (it compresses the face into a few common patterns, so rare
    # movements and single-blendshape corrections get lost); kept so models trained with it still load.
    KINDS = {"knn": "KNN", "gp": "Gaussian process", "pca_krr": "PCA + kernel ridge"}

    def label(self):
        return self.KINDS.get(getattr(self, "kind", "knn"), "KNN")

    def _features(self, X_audio, emotion, R=None):
        # Emotion is on a fixed -1..1 scale (not standardized by the training spread: a take that
        # is almost all neutral would otherwise have its tiny wobble blown up).
        z = (X_audio - self._mu_a) / self._sd_a
        if getattr(self, "_col_w", None) is not None:
            z = z * self._col_w
        parts = [z, self.emotion_weight * emotion]
        if self.use_rhubarb:
            if R is None:
                raise ValueError("This model was trained with Rhubarb features - pass R (run Rhubarb on the audio).")
            parts.append(self.rhubarb_weight * R)  # already 0..1 fractions, no standardizing
        return np.hstack(parts)

    def fit(self, X_audio, emotion, Y, audio_names, face_names, R=None):
        from sklearn.neighbors import KNeighborsRegressor
        self.audio_names, self.face_names = list(audio_names), list(face_names)
        self._mu_a, self._sd_a = X_audio.mean(0), X_audio.std(0)
        self._sd_a[self._sd_a == 0] = 1.0
        self._col_w = _context_weights(X_audio.shape[1], len(self.audio_names))
        self.use_rhubarb = R is not None
        F = self._features(X_audio, emotion, R)
        if getattr(self, "kind", "knn") == "pca_krr":
            from sklearn.decomposition import PCA
            from sklearn.kernel_ridge import KernelRidge
            idx = _even_subsample(len(F), FIT_MAX_ROWS["pca_krr"])
            n_comp = max(1, min(self.pca_components, Y.shape[1], len(idx) - 1))
            self._pca = PCA(n_components=n_comp, random_state=0).fit(Y[idx])
            self._knn = KernelRidge(kernel="rbf", alpha=self.krr_alpha, gamma=1.0 / F.shape[1])
            self._knn.fit(F[idx], self._pca.transform(Y[idx]))
        elif getattr(self, "kind", "knn") == "gp":
            # one GP for all face values: the same idea of "similar moments" for every blendshape, but each
            # blendshape keeps its own curve (normalize_y scales each one separately) - nothing is compressed
            self._knn = _fit_gp(F, Y, FIT_MAX_ROWS["face_gp"])
        else:
            k = max(1, min(self.n_neighbors, len(X_audio)))
            self._knn = KNeighborsRegressor(n_neighbors=k, weights=self.weights)
            self._knn.fit(F, Y)
        return self

    def predict(self, X_audio, emotion, R=None):
        """Per-window predictions (rows aligned with the inputs), clamped to 0..1 and smoothed."""
        out = self._knn.predict(self._features(X_audio, emotion, R))
        if getattr(self, "kind", "knn") == "pca_krr":
            out = self._pca.inverse_transform(out)
        return _smooth(np.clip(out, 0.0, 1.0), self.smooth_windows)

    def unfamiliar(self, X_audio, emotion, R=None):
        """0..1 per window, how unlike the training windows each one is - only for the GP (else None)."""
        if getattr(self, "kind", "knn") != "gp":
            return None
        return gp_unfamiliarity(self._knn, self._features(X_audio, emotion, R))

    def save(self, path):
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        import joblib
        return joblib.load(path)


# Rhubarb is kept OUT of the model for now: no Rhubarb input, no Rhubarb blended into the targets,
# whatever the caller or settings say. Flip this to True to re-enable the two options below.
ALLOW_RHUBARB_IN_TRAINING = False


def predict_face_for_audio(model, audio_features_csv, voice_keyframes, text_rows=None):
    """Audio-only face prediction for a take: voice features + the speech-emotion guess + the text-emotion
    of the transcript -> emotion KNN -> face KNN. Returns (window_midpoints, blendshape_names, values[windows x names],
    emotion[windows x 2]), or None if the inputs don't match the model."""
    names, windows = load_audio_features_csv(audio_features_csv)
    if not windows or any(n not in names for n in model.audio_names):
        return None
    X = prepare_audio(model, [[w["features"][n] for n in model.audio_names] for w in windows])
    mids = np.array([(w["start_s"] + w["end_s"]) / 2 for w in windows])
    S = np.array([emotion_at(voice_keyframes, m) for m in mids]) if voice_keyframes else np.zeros((len(mids), 2))
    Tx = text_va_for_spans(text_rows, [(w["start_s"], w["end_s"]) for w in windows])
    E = model.emotion_model.predict(X, S, Tx) if getattr(model, "emotion_model", None) is not None else S
    if model.use_rhubarb:
        return None  # Rhubarb inputs are disabled; an old model that used them can't predict from audio alone here
    return mids, list(model.face_names), model.predict(X, E), E


MOUTH_PREFIXES = ("jaw", "mouth", "tongue", "cheekPuff")


def evaluate_on_take(model, project_path):
    """How well a trained model does on a take it can be tested on (ideally one it wasn't trained on), from audio
    alone, the way Model face works. Returns a dict, or raises ValueError with a readable reason.

    face_*      mean absolute difference (0..1) between the predicted face values and the face tracked from the
                take's video, per window (all / mouth / brows / eyes), plus each blendshape's error
    head_deg    mean head-pose difference in degrees (pitch, yaw, roll)
    face_saved  the same face error when the face model is given the take's SAVED emotion curve instead of the
                emotion model's guess (how much a better emotion would help)
    emo_final   mean distance (valence/arousal) of the emotion model's guess from the saved emotion curve
    emo_face    ... from the face-emotion guess read from the video
    """
    manifest = load_project_file(project_path)
    name = manifest.get("name", os.path.basename(str(project_path)))
    af = manifest.get("audio_features_csv")
    ser_path = manifest.get("emotion_csv")
    if not af or not os.path.exists(af):
        raise ValueError(f"{name}: no voice features (analyse the take first)")
    if not ser_path or not os.path.exists(ser_path):
        raise ValueError(f"{name}: no speech-emotion guess (analyse the take first)")
    face = _face_curves_for_target(manifest)
    if face is None:
        raise ValueError(f"{name}: no tracked face to compare with (it needs a video, analysed)")
    names, windows = load_audio_features_csv(af)
    if len(windows) > 1:
        win = round(windows[0]["end_s"] - windows[0]["start_s"], 3)
        hop = round(windows[1]["start_s"] - windows[0]["start_s"], 3)
        meta = getattr(model, "meta", None) or {}
        if meta.get("window") and (meta["window"], meta["hop"]) != (win, hop):
            raise ValueError(f"window/hop differ: model {meta['window']}/{meta['hop']} s, take {win}/{hop} s")
    text_rows = []
    tx = manifest.get("text_emotion_csv")
    if tx and os.path.exists(tx):
        text_rows = load_va_curve_csv(tx)
    res = predict_face_for_audio(model, af, load_emotion_csv(ser_path), text_rows)
    if res is None:
        raise ValueError("the model doesn't match this take's voice features")
    mids, pnames, P, E = res
    fnames, curves = face
    ft = np.array([p[0] for p in curves[fnames[0]]])
    fvals = np.array([[p[1] for p in curves[n]] for n in fnames]).T
    rows, truth = [], []
    for i, w in enumerate(windows):
        m = (ft >= w["start_s"]) & (ft < w["end_s"])
        if m.any():
            rows.append(i)
            truth.append(fvals[m].mean(axis=0))
    if not rows:
        raise ValueError(f"{name}: no window overlaps the tracked face")
    rows, truth = np.array(rows), np.array(truth)
    common = [n for n in pnames if n in fnames and n not in HEAD_NAMES]
    pi = [pnames.index(n) for n in common]
    ti = [fnames.index(n) for n in common]

    def face_err(pred):
        D = np.abs(pred[rows][:, pi] - truth[:, ti])
        group = lambda test: [j for j, n in enumerate(common) if test(n)]
        out = {"all": float(D.mean())}
        for key, test in (("mouth", lambda n: n.startswith(MOUTH_PREFIXES)), ("brows", lambda n: n.startswith("brow")),
                          ("eyes", lambda n: n.startswith("eye"))):
            g = group(test)
            out[key] = float(D[:, g].mean()) if g else None
        return out, dict(zip(common, D.mean(axis=0).tolist()))

    out = {"take": name, "windows": int(len(rows))}
    fe, per = face_err(P)
    out.update({f"face_{k}": v for k, v in fe.items()})
    out["per_shape"] = per
    heads = [n for n in HEAD_NAMES if n in pnames and n in fnames]
    if heads:
        hp = P[rows][:, [pnames.index(n) for n in heads]]
        ht = truth[:, [fnames.index(n) for n in heads]]
        out["head_deg"] = dict(zip(heads, (np.abs(hp - ht).mean(axis=0) * 2 * 30.0).tolist()))
    kf_path = manifest.get("edits", {}).get("emotion_keyframes_json")
    if kf_path and os.path.exists(kf_path):
        kfs = load_keyframes_json(kf_path)
        if kfs:
            final = np.array([emotion_at(kfs, m) for m in mids])
            out["emo_final"] = float(np.hypot(*(E - final).T).mean())
            X = prepare_audio(model, [[w["features"][n] for n in model.audio_names] for w in windows])
            out["face_saved"] = face_err(model.predict(X, final))[0]["all"]
    au = _au_view(manifest, windows, P, pnames, fnames, curves)
    if au:
        out["au"] = au
    fe_path = manifest.get("face_emotion_csv")
    if fe_path and os.path.exists(fe_path):
        frows = load_va_curve_csv(fe_path)
        if frows:
            fg = np.array([emotion_at(frows, m) for m in mids])
            out["emo_face"] = float(np.hypot(*(E - fg).T).mean())
    return out


def _au_view(manifest, windows, P, pnames, fnames, curves):
    """The face in FACS terms: the predicted blendshapes turned into Action Unit estimates, compared per window
    with OpenFace's AUs for the take (when it has them). Correlation, so the scale difference between the two
    systems doesn't matter: 1 = moves up and down together, 0 = unrelated. The same is done for the face tracked
    from the video (MediaPipe) - a ceiling: how well the tracker itself agrees with OpenFace.
    Returns {"per_au": {AU: (model r, video r)}, "model": mean r, "video": mean r, "windows": n} or None."""
    from ..emotion.facs_emotion import blendshapes_to_aus, is_au_names
    path = manifest.get("facs_csv")
    if not path or not os.path.exists(path):
        return None
    an, ac = load_facs_csv(path)
    if not is_au_names(an) or not ac.get(an[0]):
        return None
    at = np.array([p[0] for p in ac[an[0]]])
    avals = np.array([[p[1] for p in ac[n]] for n in an]).T
    ft = np.array([p[0] for p in curves[fnames[0]]])
    fvals = np.array([[p[1] for p in curves[n]] for n in fnames]).T
    rows, truth, video = [], [], []
    for i, w in enumerate(windows):
        ma = (at >= w["start_s"]) & (at < w["end_s"])
        mf = (ft >= w["start_s"]) & (ft < w["end_s"])
        if ma.any() and mf.any():
            rows.append(i)
            truth.append(avals[ma].mean(axis=0))
            video.append(fvals[mf].mean(axis=0))
    if len(rows) < 10:
        return None
    truth = np.array(truth)
    pa, pv = blendshapes_to_aus(pnames, np.asarray(P)[rows])
    va, vv = blendshapes_to_aus(fnames, np.array(video))

    def r(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-9 and np.std(y) > 1e-9 else None
    per = {}
    for j, a in enumerate(an):
        if a in pa and a in va:
            per[a] = (r(pv[:, pa.index(a)], truth[:, j]), r(vv[:, va.index(a)], truth[:, j]))
    mean = lambda k: (float(np.mean([v[k] for v in per.values() if v[k] is not None]))
                      if any(v[k] is not None for v in per.values()) else None)
    return {"per_au": per, "model": mean(0), "video": mean(1), "windows": len(rows)}


def head_check(per_take, audio_names, face_names, model_kwargs):
    """Leave one take out: how far off (mean absolute error, 0..1 scale) the head-pose prediction is on the
    unseen take, against simply holding the head still (0.5). Uses each take's corrected emotion, so it is a
    best case. Returns {"model": x, "still": y, "takes": n}, or None with fewer than two takes."""
    if len(per_take) < 2:
        return None
    cols = [face_names.index(h) for h in HEAD_NAMES]
    err_m, err_s = [], []
    for i, (_, Xi, Ei, Yi) in enumerate(per_take):
        rest = [t for j, t in enumerate(per_take) if j != i]
        m = PersonalizedKNN(**model_kwargs).fit(np.vstack([t[1] for t in rest]), np.vstack([t[2] for t in rest]),
                                                np.vstack([t[3] for t in rest]), audio_names, face_names)
        pred = m.predict(Xi, Ei)[:, cols]
        err_m.append(float(np.abs(pred - Yi[:, cols]).mean()))
        err_s.append(float(np.abs(0.5 - Yi[:, cols]).mean()))
    return {"model": float(np.mean(err_m)), "still": float(np.mean(err_s)), "takes": len(per_take)}


def train_from_projects(project_paths, rhubarb_input=False, blend_targets=False, emotion_kind=None, face_kind=None,
                        context=None, **model_kwargs):
    """Builds a table per take and fits one model on all usable takes. Returns (model, report)
    where report lists per-take row counts and skipped takes with their reasons.
    emotion_kind ("knn"/"gp"), face_kind ("knn"/"gp") and context (earlier windows added to each window)
    default to the Settings values."""
    if not ALLOW_RHUBARB_IN_TRAINING:
        rhubarb_input = blend_targets = False
    st = load_settings()
    emotion_kind = emotion_kind or st.get("emotion_model_kind", "knn")
    face_kind = face_kind or st.get("face_model_kind", "knn")
    if face_kind not in ("knn", "gp"):  # e.g. the old "pca_krr", no longer offered
        face_kind = "knn"
    context = int(st.get("context_windows", 0) if context is None else context)
    model_kwargs = dict(model_kwargs, kind=face_kind, context=context)
    parts, report = [], {"used": [], "skipped": []}
    audio_names = face_names = window_hop = None
    for p in project_paths:
        table, reason = build_take_table(p, rhubarb_input, blend_targets)
        if table is None:
            report["skipped"].append(reason)
            continue
        X, E, Y, a_names, f_names, _, R, S, tmeta, Tx = table
        X = expand_context(X, context)  # within this take only, so context never crosses takes
        if window_hop is None:
            window_hop = (tmeta["window"], tmeta["hop"])
        elif (tmeta["window"], tmeta["hop"]) != window_hop:
            report["skipped"].append(f"{os.path.basename(str(p))}: analysed with window/hop "
                                     f"{tmeta['window']}/{tmeta['hop']} s, but the other takes use {window_hop[0]}/{window_hop[1]} s")
            continue
        if audio_names is None:
            audio_names, face_names = a_names, f_names
        elif a_names != audio_names or f_names != face_names:
            report["skipped"].append(f"{os.path.basename(str(p))}: feature/blendshape names differ from other takes")
            continue
        parts.append((X, E, Y, R, S, Tx))
        report.setdefault("per_take", []).append((os.path.basename(str(p)), X, E, Y))
        report["used"].append((os.path.basename(str(p)), len(X)))
        if tmeta.get("text_rows"):
            report.setdefault("with_text", []).append(os.path.basename(str(p)))
    if not parts:
        return None, report
    X = np.vstack([p[0] for p in parts])
    E = np.vstack([p[1] for p in parts])
    Y = np.vstack([p[2] for p in parts])
    R = np.vstack([p[3] for p in parts]) if rhubarb_input else None
    S = np.vstack([p[4] for p in parts])
    Tx = np.vstack([p[5] for p in parts])
    model = PersonalizedKNN(**model_kwargs).fit(X, E, Y, audio_names, face_names, R)
    model.emotion_model = EmotionKNN(kind=emotion_kind, context=context, n_base=len(audio_names)).fit(X, S, E, Tx)
    report["notes"] = []
    sd = model.emotion_model.predict(X, S, Tx).std(0)
    if float(sd.max()) < 0.02:
        report["notes"].append(f"The emotion model's guess hardly changes (it is nearly the average of the "
                               f"training emotion everywhere). Try the KNN emotion model or more varied takes.")
    from datetime import datetime
    model.meta = {"trained_at": datetime.now().strftime("%d %b %H:%M"), "takes": len(report["used"]),
                  "windows": int(len(X)), "window": window_hop[0], "hop": window_hop[1],
                  "emotion_kind": emotion_kind, "face_kind": face_kind, "context": context}
    report["rhubarb_input"], report["blend_targets"] = rhubarb_input, blend_targets
    report["head_check"] = head_check(report.pop("per_take"), audio_names, face_names, model_kwargs)
    report["rows"] = len(X)
    return model, report
