"""
Settings dialog - lets the practitioner change which models/paths/passes
run_enrollment_take() uses (Whisper size, OpenFace exe, NRC VAD lexicon path,
HSEmotion model, face sample rate, per-stage skip toggles) without editing
code. Reads/writes facepipeline.config's settings.json via
load_settings()/save_settings(), so a change here takes effect on the next
recording (the panel re-reads settings right before each take).

The sliding window/hop (SER / audio features / text / face) now lives
directly on the main panel instead of in here - it's the one thing worth
tweaking often enough (per-take, while looking at the result) that a modal
dialog got in the way. See EnrollmentPanel._apply_window_hop().
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ..config import load_settings, save_settings
from .theme import BG, PANEL2, TEXT, TEXT_DIM


class SettingsDialog(tk.Toplevel):
    def __init__(self, parent, on_saved=None):
        super().__init__(parent)
        self.on_saved = on_saved
        self.title("Settings")
        self.configure(bg=BG)
        self.geometry("620x800")
        self.transient(parent)
        self.grab_set()

        self.settings = load_settings()

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Light.TCombobox", fieldbackground=PANEL2, background=PANEL2,
                         foreground=TEXT, arrowcolor=TEXT, selectbackground=PANEL2,
                         selectforeground=TEXT)

        # Save/Cancel stay at the bottom; everything above them scrolls.
        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(side="bottom", fill="x", padx=14, pady=(6, 14))
        outer = tk.Frame(self, bg=BG)
        outer.pack(side="top", fill="both", expand=True, padx=(14, 0), pady=(14, 0))
        canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
        vbar = tk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(canvas, bg=BG)
        win = canvas.create_window(0, 0, window=body, anchor="nw")
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width - 10))

        def _wheel(e):
            if canvas.yview() != (0.0, 1.0):  # only when there is something to scroll
                canvas.yview_scroll(int(-e.delta / 120) or (-1 if e.delta > 0 else 1), "units")
        outer.bind("<Enter>", lambda e: outer.bind_all("<MouseWheel>", _wheel))  # like the panel's own lists
        outer.bind("<Leave>", lambda e: outer.unbind_all("<MouseWheel>"))

        self._section(body, "Speech-to-text")
        self.whisper_var = tk.StringVar(value=self.settings["whisper_model"])
        self._combo_row(body, "Whisper model size", self.whisper_var,
                         ["tiny", "base", "small", "medium", "large"])

        self._section(body, "Face target")
        self.face_target_var = tk.StringVar(value=self.settings.get("face_target", "blendshapes"))
        self._combo_row(body, "Record / predict", self.face_target_var,
                         ["blendshapes", "action_units"])

        self._section(body, "Facial Action Units (OpenFace)")
        self.openface_var = tk.StringVar(value=self.settings["openface_exe"] or "")
        self._path_row(body, "OpenFace FeatureExtraction.exe", self.openface_var,
                        [("Executable", "*.exe"), ("All files", "*.*")])

        self._section(body, "Lip-sync (Rhubarb)")
        self.rhubarb_var = tk.StringVar(value=self.settings.get("rhubarb_exe") or "")
        self._path_row(body, "rhubarb.exe", self.rhubarb_var,
                        [("Executable", "*.exe"), ("All files", "*.*")])

        self._section(body, "Text-emotion")
        tk.Label(body, text="NRC VAD lexicon (optional; VADER is used if blank).",
                 bg=BG, fg=TEXT_DIM, justify="left", font=("Helvetica", 8)).pack(fill="x", pady=(0, 2))
        self.nrc_var = tk.StringVar(value=self.settings["nrc_vad_lexicon_path"] or "")
        self._path_row(body, "NRC VAD Lexicon .txt", self.nrc_var,
                        [("Text files", "*.txt"), ("All files", "*.*")])

        self._section(body, "Face-emotion (HSEmotion)")
        row = tk.Frame(body, bg=BG)
        row.pack(fill="x", pady=(0, 8))
        tk.Label(row, text="Model name", bg=BG, fg=TEXT).pack(side="left")
        self.hsemotion_var = tk.StringVar(value=self.settings["hsemotion_model"])
        tk.Entry(row, textvariable=self.hsemotion_var, width=22, bg=PANEL2, fg=TEXT,
                 insertbackground=TEXT, relief="flat").pack(side="left", padx=(4, 16))
        tk.Label(row, text="Frames checked per second", bg=BG, fg=TEXT).pack(side="left")
        self.face_fps_var = tk.StringVar(value=str(self.settings["face_sample_fps"]))
        tk.Entry(row, textvariable=self.face_fps_var, width=6, bg=PANEL2, fg=TEXT,
                 insertbackground=TEXT, relief="flat").pack(side="left", padx=4)

        self._section(body, "Model (used when you train)")
        self.emo_kind_labels = {"KNN": "knn", "Gaussian process": "gp"}
        self.face_kind_labels = {"KNN": "knn", "Gaussian process": "gp"}
        row = tk.Frame(body, bg=BG)
        row.pack(fill="x", pady=(0, 4))
        tk.Label(row, text="Emotion model", bg=BG, fg=TEXT, width=14, anchor="w").pack(side="left")
        cur = {v: k for k, v in self.emo_kind_labels.items()}.get(self.settings.get("emotion_model_kind", "knn"), "KNN")
        self.emo_kind_var = tk.StringVar(value=cur)
        tk.OptionMenu(row, self.emo_kind_var, *self.emo_kind_labels).pack(side="left")
        row = tk.Frame(body, bg=BG)
        row.pack(fill="x", pady=(0, 4))
        tk.Label(row, text="Face model", bg=BG, fg=TEXT, width=14, anchor="w").pack(side="left")
        cur = {v: k for k, v in self.face_kind_labels.items()}.get(self.settings.get("face_model_kind", "knn"), "KNN")
        self.face_kind_var = tk.StringVar(value=cur)
        tk.OptionMenu(row, self.face_kind_var, *self.face_kind_labels).pack(side="left")
        row = tk.Frame(body, bg=BG)
        row.pack(fill="x", pady=(0, 8))
        tk.Label(row, text="Past windows", bg=BG, fg=TEXT, width=14, anchor="w").pack(side="left")
        self.context_var = tk.StringVar(value=str(self.settings.get("context_windows", 0)))
        tk.Entry(row, textvariable=self.context_var, width=4, bg=PANEL2, fg=TEXT,
                 insertbackground=TEXT, relief="flat").pack(side="left", padx=4)
        tk.Label(row, text="each window also uses this many windows before it (0 = none).",
                 bg=BG, fg=TEXT_DIM, font=("Helvetica", 8)).pack(side="left", padx=(6, 0))

        self._section(body, "Voice emotion")
        row = tk.Frame(body, bg=BG)
        row.pack(fill="x", pady=(0, 8))
        tk.Label(row, text="Sound heard per window (s)", bg=BG, fg=TEXT).pack(side="left")
        self.ser_ctx_var = tk.StringVar(value=str(self.settings.get("ser_context_seconds", 2.5)))
        tk.Entry(row, textvariable=self.ser_ctx_var, width=6, bg=PANEL2, fg=TEXT,
                 insertbackground=TEXT, relief="flat").pack(side="left", padx=4)
        tk.Label(row, text="(run extraction again and retrain after changing)", bg=BG, fg=TEXT_DIM,
                 font=("Helvetica", 8)).pack(side="left", padx=(6, 0))

        self._section(body, "Sending to")
        row = tk.Frame(body, bg=BG)
        row.pack(fill="x", pady=(0, 8))
        tk.Label(row, text="IP", bg=BG, fg=TEXT).pack(side="left")
        self.send_ip_var = tk.StringVar(value=str(self.settings["send_ip"]))
        tk.Entry(row, textvariable=self.send_ip_var, width=18, bg=PANEL2, fg=TEXT,
                 insertbackground=TEXT, relief="flat").pack(side="left", padx=(4, 16))
        tk.Label(row, text="Port", bg=BG, fg=TEXT).pack(side="left")
        self.send_port_var = tk.StringVar(value=str(self.settings["send_port"]))
        tk.Entry(row, textvariable=self.send_port_var, width=7, bg=PANEL2, fg=TEXT,
                 insertbackground=TEXT, relief="flat").pack(side="left", padx=4)

        self._section(body, "Skip stages")
        self.skip_vars = {}
        for key, label in [
            ("skip_ser", "Voice-emotion (SpeechBrain SER)"),
            ("skip_facs", "Face blendshapes / Action Units"),
            ("skip_audio_features", "Audio features (openSMILE)"),
            ("skip_text_emotion", "Text-emotion"),
            ("skip_face_emotion", "Face-emotion (HSEmotion)"),
            ("skip_facs_emotion", "FACS emotion (OpenFace Action Units, next to the blendshapes)"),
        ]:
            var = tk.BooleanVar(value=bool(self.settings.get(key, False)))
            tk.Checkbutton(body, text=label, variable=var, bg=BG, fg=TEXT, selectcolor=PANEL2,
                           activebackground=BG, activeforeground=TEXT, anchor="w").pack(fill="x")
            self.skip_vars[key] = var

        tk.Button(btn_row, text="Cancel", command=self.destroy, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="right", padx=(6, 0))
        tk.Button(btn_row, text="Save", command=self._save, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=10).pack(side="right")

    def _section(self, parent, title):
        tk.Label(parent, text=title, bg=BG, fg=TEXT, font=("Helvetica", 9, "bold"),
                 anchor="w").pack(fill="x", pady=(10, 4))

    def _combo_row(self, parent, label, var, values):
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", pady=(0, 8))
        tk.Label(row, text=label, bg=BG, fg=TEXT).pack(side="left")
        ttk.Combobox(row, textvariable=var, values=values, state="readonly",
                     style="Light.TCombobox", width=12).pack(side="left", padx=(8, 0))

    def _path_row(self, parent, title, var, filetypes):
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", pady=(0, 8))
        tk.Entry(row, textvariable=var, bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                 relief="flat").pack(side="left", fill="x", expand=True)

        def browse():
            path = filedialog.askopenfilename(title=title, filetypes=filetypes, parent=self)
            if path:
                var.set(path)

        tk.Button(row, text="Browse...", command=browse, bg=PANEL2, fg=TEXT,
                  relief="flat", bd=0, padx=8).pack(side="left", padx=(6, 0))

    def _save(self):
        try:
            face_sample_fps = float(self.face_fps_var.get().strip())
        except ValueError:
            messagebox.showerror("Invalid number", "Face sample-fps must be a number.", parent=self)
            return

        try:
            context_windows = int(self.context_var.get().strip())
            if not 0 <= context_windows <= 16:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid number", "Time context must be a whole number from 0 to 16.", parent=self)
            return

        try:
            ser_context = float(self.ser_ctx_var.get().strip())
            if ser_context <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid number", "Voice emotion seconds must be a number above 0.", parent=self)
            return

        try:
            send_port = int(self.send_port_var.get().strip())
            if not 1 <= send_port <= 65535:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid port", "Port must be a number from 1 to 65535.", parent=self)
            return
        send_ip = self.send_ip_var.get().strip()
        if not send_ip:
            messagebox.showerror("Invalid IP", "Enter an IP address (127.0.0.1 for this computer).", parent=self)
            return

        new_settings = dict(self.settings)
        new_settings.update({
            "whisper_model": self.whisper_var.get(),
            "face_target": self.face_target_var.get(),
            "openface_exe": self.openface_var.get().strip() or None,
            "rhubarb_exe": self.rhubarb_var.get().strip() or None,
            "nrc_vad_lexicon_path": self.nrc_var.get().strip() or None,
            "hsemotion_model": self.hsemotion_var.get().strip(),
            "face_sample_fps": face_sample_fps,
            "ser_context_seconds": ser_context,
            "emotion_model_kind": self.emo_kind_labels[self.emo_kind_var.get()],
            "face_model_kind": self.face_kind_labels[self.face_kind_var.get()],
            "context_windows": context_windows,
            "send_ip": send_ip,
            "send_port": send_port,
        })
        for key, var in self.skip_vars.items():
            new_settings[key] = bool(var.get())

        save_settings(new_settings)
        self.destroy()
        if self.on_saved:
            self.on_saved(new_settings)
