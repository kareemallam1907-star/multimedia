"""
gui.py
──────
WatermarkApp – the main Tkinter GUI window.
Depends on: algorithms.py, utils.py
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from algorithms import ALGORITHMS, ALGO_INFO

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────

POSITIONS = ["Center", "Top-Left", "Top-Right", "Bottom-Left", "Bottom-Right", "Full"]

SUPPORTED_FORMATS = (
    ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"),
    ("All files",   "*.*"),
)


# ─────────────────────────────────────────────────────────────────────────────
#  Main Application
# ─────────────────────────────────────────────────────────────────────────────

class WatermarkApp(tk.Tk):
    """Main application window."""

    # ── colour palette ────────────────────────────────────────────────────────
    BG      = "#0f0f14"
    PANEL   = "#1a1a24"
    ACCENT  = "#7c5cbf"
    ACCENT2 = "#4ecdc4"
    TEXT    = "#e8e8f0"
    SUBTEXT = "#888899"
    BORDER  = "#2e2e42"
    SUCCESS = "#50fa7b"
    WARNING = "#ffb86c"
    DANGER  = "#ff5555"

    PREVIEW_W = 400
    PREVIEW_H = 300

    def __init__(self):
        super().__init__()

        self.title("⬡  WaterMark Studio")
        self.configure(bg=self.BG)
        self.resizable(True, True)
        self.minsize(1100, 720)

        # ── state ─────────────────────────────────────────────────────────────
        self.main_img_path = None
        self.wm_img_path   = None
        self.main_cv       = None   # numpy BGR
        self.wm_cv         = None
        self.result_cv     = None

        self._build_styles()
        self._build_ui()

    # ── ttk style ─────────────────────────────────────────────────────────────
    def _build_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure("TFrame",       background=self.BG)
        style.configure("Panel.TFrame", background=self.PANEL)

        style.configure("TLabel",
                        background=self.BG, foreground=self.TEXT,
                        font=("Consolas", 10))
        style.configure("Title.TLabel",
                        background=self.BG, foreground=self.TEXT,
                        font=("Consolas", 18, "bold"))
        style.configure("Sub.TLabel",
                        background=self.PANEL, foreground=self.SUBTEXT,
                        font=("Consolas", 9))
        style.configure("PanelH.TLabel",
                        background=self.PANEL, foreground=self.TEXT,
                        font=("Consolas", 10))
        style.configure("Badge.TLabel",
                        background=self.ACCENT, foreground="#ffffff",
                        font=("Consolas", 9, "bold"), padding=(6, 2))
        style.configure("Ok.TLabel",
                        background=self.PANEL, foreground=self.SUCCESS,
                        font=("Consolas", 9))

        style.configure("TCombobox",
                        fieldbackground=self.BORDER, background=self.PANEL,
                        foreground=self.TEXT, selectbackground=self.ACCENT,
                        font=("Consolas", 10))
        style.map("TCombobox",
                  fieldbackground=[("readonly", self.BORDER)],
                  foreground=[("readonly", self.TEXT)])

        style.configure("TScale",
                        background=self.PANEL,
                        troughcolor=self.BORDER,
                        sliderthickness=14)

    # ── button factory ────────────────────────────────────────────────────────
    def _btn(self, parent, text, cmd, color=None, width=22):
        color = color or self.ACCENT
        b = tk.Button(
            parent, text=text, command=cmd,
            bg=color, fg="#ffffff",
            activebackground=self.ACCENT2, activeforeground="#000000",
            relief="flat", cursor="hand2",
            font=("Consolas", 10, "bold"),
            width=width, pady=6,
            bd=0, highlightthickness=0,
        )
        b.bind("<Enter>", lambda e: b.configure(bg=self.ACCENT2, fg="#000000"))
        b.bind("<Leave>", lambda e: b.configure(bg=color, fg="#ffffff"))
        return b

    # ── canvas placeholder ────────────────────────────────────────────────────
    def _canvas(self, parent, label_text):
        frame = ttk.Frame(parent, style="Panel.TFrame")
        ttk.Label(frame, text=label_text, style="PanelH.TLabel").pack(
            anchor="w", padx=10, pady=(8, 2))

        cv = tk.Canvas(frame,
                       width=self.PREVIEW_W, height=self.PREVIEW_H,
                       bg="#111118", highlightthickness=1,
                       highlightbackground=self.BORDER)
        cv.pack(padx=10, pady=(0, 10))
        cv.create_text(self.PREVIEW_W // 2, self.PREVIEW_H // 2,
                       text="No image loaded", fill=self.SUBTEXT,
                       font=("Consolas", 11))
        return frame, cv

    # ── UI construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        # title bar
        top = ttk.Frame(self)
        top.pack(fill="x", padx=20, pady=(16, 0))
        ttk.Label(top, text="⬡  WaterMark Studio", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="v1.0  •  8 algorithms",
                  style="Sub.TLabel", background=self.BG,
                  foreground=self.SUBTEXT).pack(side="left", padx=12, pady=4)

        tk.Frame(self, bg=self.BORDER, height=1).pack(fill="x", padx=20, pady=8)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=20, pady=(0, 16))

        self._build_left_panel(body)
        self._build_right_panel(body)

        # status bar
        self.status_var = tk.StringVar(value="Ready  –  Load images to begin.")
        tk.Label(self, textvariable=self.status_var,
                 bg="#0b0b10", fg=self.SUBTEXT,
                 font=("Consolas", 9), anchor="w", padx=12, pady=4
                 ).pack(fill="x", side="bottom")

    # ── left control panel ────────────────────────────────────────────────────
    def _build_left_panel(self, parent):
        left = ttk.Frame(parent, style="Panel.TFrame")
        left.pack(side="left", fill="y", padx=(0, 12))
        left.configure(width=280)
        left.pack_propagate(False)

        pad = {"padx": 16, "pady": 4}

        self._section(left, "  IMAGES")
        self._btn(left, "📁  Load Main Image", self._load_main).pack(fill="x", **pad)
        self.lbl_main = ttk.Label(left, text="No file selected",
                                  style="Sub.TLabel", wraplength=240)
        self.lbl_main.pack(fill="x", padx=16)

        ttk.Frame(left, height=6, style="Panel.TFrame").pack()

        self._btn(left, "📁  Load Watermark Image", self._load_watermark).pack(fill="x", **pad)
        self.lbl_wm = ttk.Label(left, text="No file selected",
                                style="Sub.TLabel", wraplength=240)
        self.lbl_wm.pack(fill="x", padx=16)

        self._sep(left)
        self._section(left, "  ALGORITHM")
        self.algo_var = tk.StringVar(value=list(ALGORITHMS.keys())[0])
        combo = ttk.Combobox(left, textvariable=self.algo_var,
                             values=list(ALGORITHMS.keys()),
                             state="readonly", font=("Consolas", 10))
        combo.pack(fill="x", **pad)
        combo.bind("<<ComboboxSelected>>", lambda e: self._update_algo_info())

        self.algo_info = ttk.Label(left, text="", style="Sub.TLabel", wraplength=240)
        self.algo_info.pack(fill="x", padx=16, pady=(2, 0))
        self._update_algo_info()

        self._sep(left)
        self._section(left, "  POSITION")
        self.pos_var = tk.StringVar(value="Center")
        ttk.Combobox(left, textvariable=self.pos_var,
                     values=POSITIONS, state="readonly",
                     font=("Consolas", 10)).pack(fill="x", **pad)

        self._sep(left)
        self._section(left, "  STRENGTH")
        row = ttk.Frame(left, style="Panel.TFrame")
        row.pack(fill="x", **pad)
        self.strength_var = tk.DoubleVar(value=0.5)
        ttk.Scale(row, from_=0.0, to=1.0, variable=self.strength_var,
                  orient="horizontal",
                  command=self._update_strength_label).pack(side="left", fill="x", expand=True)
        self.strength_lbl = ttk.Label(row, text="0.50",
                                      style="PanelH.TLabel", width=5)
        self.strength_lbl.pack(side="left")

        self._sep(left)
        self._section(left, "  ACTIONS")
        self._btn(left, "▶  Apply Watermark",  self._apply,  color="#6c3fa0").pack(fill="x", **pad)
        ttk.Frame(left, height=4, style="Panel.TFrame").pack()
        self._btn(left, "👁  Preview",          self._preview, color="#2d6a4f").pack(fill="x", **pad)
        ttk.Frame(left, height=4, style="Panel.TFrame").pack()
        self._btn(left, "💾  Save Result",      self._save,   color="#1d4e89").pack(fill="x", **pad)
        ttk.Frame(left, height=4, style="Panel.TFrame").pack()
        self._btn(left, "↺  Reset",             self._reset,  color="#5c3a1e").pack(fill="x", **pad)

    # ── right preview area ────────────────────────────────────────────────────
    def _build_right_panel(self, parent):
        right = ttk.Frame(parent)
        right.pack(side="left", fill="both", expand=True)

        previews = ttk.Frame(right)
        previews.pack(fill="both", expand=True)

        orig_frame, self.canvas_orig = self._canvas(previews, "  Original Image")
        orig_frame.pack(side="left", fill="both", expand=True, padx=(0, 6))

        res_frame, self.canvas_result = self._canvas(previews, "  Watermarked Image")
        res_frame.pack(side="left", fill="both", expand=True)

        info_row = ttk.Frame(right, style="Panel.TFrame")
        info_row.pack(fill="x", pady=(8, 0))
        self.info_lbl = ttk.Label(info_row, text="", style="Sub.TLabel")
        self.info_lbl.pack(padx=12, pady=6)

    # ── helpers ───────────────────────────────────────────────────────────────
    def _section(self, parent, text):
        ttk.Label(parent, text=text, style="Badge.TLabel",
                  background=self.ACCENT).pack(fill="x", padx=16, pady=(10, 4))

    def _sep(self, parent):
        tk.Frame(parent, bg=self.BORDER, height=1).pack(fill="x", padx=16, pady=6)

    def _update_strength_label(self, _=None):
        self.strength_lbl.configure(text=f"{self.strength_var.get():.2f}")

    def _update_algo_info(self):
        self.algo_info.configure(text=ALGO_INFO.get(self.algo_var.get(), ""))

    def _status(self, msg):
        self.status_var.set(f"  {msg}")

    # ── file loading ──────────────────────────────────────────────────────────
    def _load_image(self, title):
        """Open file dialog from D:/ and return (path, cv_image)."""
        start = "D:/" if os.path.exists("D:/") else os.path.expanduser("~")
        path  = filedialog.askopenfilename(
            title=title, initialdir=start, filetypes=SUPPORTED_FORMATS)
        if not path:
            return None, None
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Could not decode image.")
            return path, img
        except Exception as exc:
            messagebox.showerror("Load Error", f"Failed to open image:\n{exc}")
            return None, None

    def _load_main(self):
        path, img = self._load_image("Select Main Image")
        if img is None:
            return
        self.main_img_path = path
        self.main_cv       = img
        self.result_cv     = None
        self.lbl_main.configure(text=f"✔ {os.path.basename(path)}", foreground=self.SUCCESS)
        self._show_canvas(self.canvas_orig, img)
        self._clear_canvas(self.canvas_result)
        self._status(f"Main image loaded: {os.path.basename(path)}")

    def _load_watermark(self):
        path, img = self._load_image("Select Watermark Image")
        if img is None:
            return
        self.wm_img_path = path
        self.wm_cv       = img
        self.lbl_wm.configure(text=f"✔ {os.path.basename(path)}", foreground=self.SUCCESS)
        self._status(f"Watermark image loaded: {os.path.basename(path)}")

    # ── canvas display ────────────────────────────────────────────────────────
    def _cv_to_tk(self, cv_img):
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail((self.PREVIEW_W, self.PREVIEW_H), Image.LANCZOS)
        return ImageTk.PhotoImage(pil)

    def _show_canvas(self, canvas, cv_img):
        canvas.delete("all")
        tk_img = self._cv_to_tk(cv_img)
        canvas.create_image(self.PREVIEW_W // 2, self.PREVIEW_H // 2,
                            anchor="center", image=tk_img)
        canvas._tk_img = tk_img   # prevent GC

    def _clear_canvas(self, canvas):
        canvas.delete("all")
        canvas.create_text(self.PREVIEW_W // 2, self.PREVIEW_H // 2,
                           text="No image", fill=self.SUBTEXT,
                           font=("Consolas", 11))

    # ── core actions ──────────────────────────────────────────────────────────
    def _validate(self):
        if self.main_cv is None:
            messagebox.showwarning("Missing Image", "Please load a Main Image first.")
            return False
        if self.wm_cv is None:
            messagebox.showwarning("Missing Image", "Please load a Watermark Image first.")
            return False
        return True

    def _apply(self):
        if not self._validate():
            return
        algo_name = self.algo_var.get()
        fn        = ALGORITHMS[algo_name]
        strength  = self.strength_var.get()
        position  = self.pos_var.get()

        self._status(f"Applying {algo_name}…")
        self.update()
        try:
            result = fn(self.main_cv.copy(), self.wm_cv.copy(), strength, position)
        except Exception as exc:
            messagebox.showerror("Algorithm Error", f"{algo_name} failed:\n{exc}")
            self._status("Error during watermarking.")
            return

        self.result_cv = result
        self._show_canvas(self.canvas_result, result)
        h, w = result.shape[:2]
        self.info_lbl.configure(
            text=(f"Algorithm: {algo_name}  |  Position: {position}  |  "
                  f"Strength: {strength:.2f}  |  Size: {w}×{h}"),
            foreground=self.SUCCESS)
        self._status(f"Watermark applied with {algo_name}.")

    def _preview(self):
        """Apply at half-strength to preview; does NOT commit result_cv."""
        if not self._validate():
            return
        fn       = ALGORITHMS[self.algo_var.get()]
        strength = self.strength_var.get() * 0.5
        self._status("Generating preview…")
        self.update()
        try:
            preview = fn(self.main_cv.copy(), self.wm_cv.copy(),
                         strength, self.pos_var.get())
        except Exception as exc:
            messagebox.showerror("Preview Error", str(exc))
            return
        self._show_canvas(self.canvas_result, preview)
        self._status("Preview shown (half-strength). Click 'Apply' to commit.")

    def _save(self):
        if self.result_cv is None:
            messagebox.showwarning("Nothing to Save", "Apply a watermark first.")
            return
        start = "D:/" if os.path.exists("D:/") else os.path.expanduser("~")
        path  = filedialog.asksaveasfilename(
            title="Save Watermarked Image", initialdir=start,
            defaultextension=".png",
            filetypes=[("PNG","*.png"),("JPEG","*.jpg"),("BMP","*.bmp"),("All","*.*")])
        if not path:
            return
        try:
            ext = os.path.splitext(path)[1].lower()
            params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else []
            cv2.imwrite(path, self.result_cv, params)
            self._status(f"Saved → {path}")
            messagebox.showinfo("Saved", f"Image saved to:\n{path}")
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))

    def _reset(self):
        self.main_img_path = self.wm_img_path = None
        self.main_cv = self.wm_cv = self.result_cv = None
        self.lbl_main.configure(text="No file selected", foreground=self.SUBTEXT)
        self.lbl_wm.configure( text="No file selected", foreground=self.SUBTEXT)
        self._clear_canvas(self.canvas_orig)
        self._clear_canvas(self.canvas_result)
        self.strength_var.set(0.5)
        self.algo_var.set(list(ALGORITHMS.keys())[0])
        self.pos_var.set("Center")
        self.info_lbl.configure(text="")
        self._update_algo_info()
        self._status("Reset complete.")
