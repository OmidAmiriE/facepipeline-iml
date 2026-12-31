"""
Small dialog for starting a new enrollment take from inside the panel:
collects a take name, optional camera/audio device overrides, a max
recording length, and (for "alignment mode") a known script to retime
Whisper's timestamps onto instead of trusting Whisper's own transcription.
"""

import os
import re
import tkinter as tk
from tkinter import messagebox, ttk

from .theme import BG, PANEL2, TEXT, TEXT_DIM


RECORDINGS_DIR = "recordings"  # where run_enrollment_take() writes (see EnrollmentPanel._record_worker)
_TAKE_EXTS = (".mp4", ".wav", ".avi", ".faceanim")


def _name_taken(name):
    return any(os.path.exists(os.path.join(RECORDINGS_DIR, name + ext)) for ext in _TAKE_EXTS)


def next_take_name():
    """take_NN with NN one higher than the highest existing take number (take_01 if none)."""
    highest = 0
    if os.path.isdir(RECORDINGS_DIR):
        for f in os.listdir(RECORDINGS_DIR):
            m = re.match(r"^take_(\d+)", f)
            if m:
                highest = max(highest, int(m.group(1)))
    return f"take_{highest + 1:02d}"


def unique_take_name(name):
    """name itself if free, otherwise the same name with its trailing number counted up (or _02,
    _03... appended) until nothing in recordings/ uses it - so a take never overwrites an old one."""
    if not _name_taken(name):
        return name
    m = re.match(r"^(.*?)(\d+)$", name)
    if m:
        prefix, width, n = m.group(1), len(m.group(2)), int(m.group(2)) + 1
        while _name_taken(f"{prefix}{n:0{width}d}"):
            n += 1
        return f"{prefix}{n:0{width}d}"
    n = 2
    while _name_taken(f"{name}_{n:02d}"):
        n += 1
    return f"{name}_{n:02d}"


class RecordDialog(tk.Toplevel):
    def __init__(self, parent, on_start):
        super().__init__(parent)
        self.on_start = on_start
        self.title("New enrollment take")
        self.configure(bg=BG)
        self.geometry("440x460")
        self.transient(parent)
        self.grab_set()

        pad = {"padx": 14, "pady": (10, 2)}

        tk.Label(self, text="Take name", bg=BG, fg=TEXT, anchor="w").pack(fill="x", **pad)
        self.name_var = tk.StringVar(value=next_take_name())
        tk.Entry(self, textvariable=self.name_var, bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                 relief="flat").pack(fill="x", padx=14)

        row = tk.Frame(self, bg=BG)
        row.pack(fill="x", **pad)
        tk.Label(row, text="Camera index", bg=BG, fg=TEXT).pack(side="left")
        self.camera_var = tk.StringVar(value="0")
        tk.Entry(row, textvariable=self.camera_var, width=6, bg=PANEL2, fg=TEXT,
                 insertbackground=TEXT, relief="flat").pack(side="left", padx=6)
        tk.Label(row, text="Max length (s)", bg=BG, fg=TEXT).pack(side="left", padx=(20, 0))
        self.seconds_var = tk.StringVar(value="120")
        tk.Entry(row, textvariable=self.seconds_var, width=8, bg=PANEL2, fg=TEXT,
                 insertbackground=TEXT, relief="flat").pack(side="left", padx=6)

        tk.Label(self, text="Audio input device",
                 bg=BG, fg=TEXT, anchor="w").pack(fill="x", **pad)
        self.input_devices = self._query_input_devices()
        device_labels = [label for label, _ in self.input_devices]
        self.device_var = tk.StringVar(value=device_labels[0])

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Dark.TCombobox", fieldbackground=PANEL2, background=PANEL2,
                         foreground=TEXT, arrowcolor=TEXT, selectbackground=PANEL2,
                         selectforeground=TEXT)
        device_combo = ttk.Combobox(self, textvariable=self.device_var, values=device_labels,
                                     state="readonly", style="Dark.TCombobox")
        device_combo.pack(fill="x", padx=14)

        self.align_var = tk.BooleanVar(value=False)
        tk.Checkbutton(self, text="Use a script",
                       variable=self.align_var, command=self._toggle_align, bg=BG, fg=TEXT,
                       selectcolor=PANEL2, activebackground=BG, activeforeground=TEXT,
                       anchor="w").pack(fill="x", padx=10, pady=(10, 0))
        tk.Label(self, text="Paste the script below. It is timed to the audio.", bg=BG, fg=TEXT_DIM, justify="left",
                 font=("Helvetica", 8)).pack(fill="x", padx=14, pady=(2, 4))

        self.script_text = tk.Text(self, height=6, bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                                    relief="flat", state="disabled")
        self.script_text.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(fill="x", padx=14, pady=(0, 14))
        tk.Button(btn_row, text="Cancel", command=self.destroy, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="right", padx=(6, 0))
        tk.Button(btn_row, text="Start recording", command=self._start, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="right")

    def _toggle_align(self):
        self.script_text.config(state="normal" if self.align_var.get() else "disabled")

    def _query_input_devices(self):
        """Returns [(label, device_index_or_None), ...] - input-capable devices only, "Default" first."""
        options = [("System default", None)]
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            default_in = sd.default.device[0]
        except Exception as e:
            print(f"[warn] could not list audio devices: {e}")
            return options
        for idx, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0:
                label = f"{idx}: {d['name']}"
                if idx == default_in:
                    label += "  (system default)"
                options.append((label, idx))
        return options

    def _start(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showerror("Missing name", "Give this take a name.", parent=self)
            return
        name = unique_take_name(name)  # never overwrite an existing take
        try:
            camera_index = int(self.camera_var.get().strip())
        except ValueError:
            messagebox.showerror("Invalid camera index", "Camera index must be an integer.", parent=self)
            return
        device_index = dict(self.input_devices).get(self.device_var.get())
        try:
            seconds = float(self.seconds_var.get().strip())
        except ValueError:
            messagebox.showerror("Invalid duration", "Max seconds must be a number.", parent=self)
            return

        reference_text = None
        if self.align_var.get():
            reference_text = self.script_text.get("1.0", "end").strip()
            if not reference_text:
                messagebox.showerror("Missing script", "Alignment mode is on but no script was entered.",
                                      parent=self)
                return

        self.destroy()
        self.on_start(
            out_name=name, reference_text=reference_text, camera_index=camera_index,
            device_index=device_index, seconds=seconds,
        )
