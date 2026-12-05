# -*- coding: utf-8 -*-
"""
Light-field closed-loop capture - online guidance GUI

Run: double-click run_capture_gui.bat, or  python lf_capture_gui.py  in the iavi environment
  1. Choose a new folder (the same as the EOS Utility destination) and click "Start"
  2. The large text on the right is the action to do now: do it, then shoot in EOS Utility
  3. Each photo is analysed when it arrives: if it passes you get the next step, otherwise the reason

The main window answers one question: what to do now. Checks, plan, log and settings are in the "Details" window.
All decisions are in lf_analysis.py; this file only displays, receives photos and runs background threads:
  watcher thread:  scans the folder for new, completely written photos
  measure thread:  reads the image, finds the chessboard, computes the pose (the slow part)
  main thread:     Tk GUI and session state; all state changes happen here, so no locks are needed
"""

import argparse
import json
import os
import queue
import shutil
import threading
import time
import tkinter as tk
import traceback
from tkinter import filedialog, font as tkfont, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import lf_export
from lf_analysis import CaptureSession, measure_photo
from lf_common import (CALIB_DIR, DATA_DIR, LOG_DIRNAME, PROJECT_DIR, FolderWatcher, Intrinsics, list_images,
                       load_settings, resolve_path, save_settings)

FAMILY = "Segoe UI"
BG, PANEL = "#f3f3f3", "#ffffff"
INK, SUB, MUTED = "#1f1f1f", "#444444", "#777777"
VERDICT_COLORS = {"ok": ("#e6f4ea", "#137333"), "warn": ("#fef7e0", "#8a6100"), "bad": ("#fce8e6", "#b3261e")}
LOG_COLORS = {"ok": "#137333", "bad": "#b3261e", "warn": "#8a6100", "info": "#333333"}
RESULT_MARK = {"ok": "✓", "bad": "✗", "warn": "!", "na": "–"}
ACTION_SIZES = (30, 26, 22, 18, 15)    # sizes of the large action text, reduced step by step when it does not fit

# the settings tab only holds what changes with the scene; check thresholds etc. live in lf_settings.json
SETTING_FIELDS = [
    ("board_cols", "Chessboard inner corners (columns)", int),
    ("board_rows", "Chessboard inner corners (rows)", int),
    ("square_mm", "Square size (mm)", float),
    ("intrinsics_path", "Intrinsics file", str),
    ("photo_format", "Photo format", str),
    ("mm_per_turn", "Rail nominal mm per turn", float),
    ("scout_turns", "Scout baseline (turns)", int),
    ("scout_dir_name", "Scout crank direction", str),
    ("plan_mode", "Planning mode", str),
    ("fixed_step_turns", "Fixed spacing (turns)", int),
    ("budget", "View budget", int),
    ("projector", "Projected-texture mode", bool),
    ("beep", "Sound", bool),
]
# "Projector" tab: things that only change while aiming the projector
PROJ_FIELDS = [
    ("proj_every", "Projector-on photo every n positions", int),
    ("proj_area", "Projection area x0,y0,x1,y1 (0-1)", "area"),
    ("proj_dot_px", "Dot size (projector pixels)", int),
    ("proj_density", "Dot density (0-1)", float),
    ("proj_x", "Projector screen left x", int),
    ("proj_y", "Projector screen top y", int),
    ("proj_w", "Projector screen width", int),
    ("proj_h", "Projector screen height", int),
]
LOCKED_KEYS = ("board_cols", "board_rows", "square_mm", "scout_turns", "mm_per_turn", "photo_format")
CHOICES = {"scout_dir_name": ("clockwise", "counterclockwise"), "plan_mode": ("adaptive", "auto", "fixed"),
           "photo_format": ("raw", "jpg", "auto")}


def beep(kind):
    try:
        import winsound
    except ImportError:
        return

    def run():
        if kind == "ok":
            winsound.Beep(1200, 120)
        else:
            for _ in range(3):
                winsound.Beep(500, 180)
    threading.Thread(target=run, daemon=True).start()


def projector_pattern(cfg, outline=False):
    """Random-dot pattern drawn only inside proj_area, the rest black (do not light the background chessboard and
    wall, which would disturb detection and scene tracking). Fixed random seed: the projector does not move, so every
    view sees the dots "stuck" on the object surface - texture added to the object.
    Like the single-shot speckle of Lab5: no Gray code / phase shifting is needed to decode projector coordinates,
    because the correspondences come from the many light-field views."""
    w, h, dot = int(cfg["proj_w"]), int(cfg["proj_h"]), max(1, int(cfg["proj_dot_px"]))
    rng = np.random.default_rng(2026)
    dots = (rng.random((h // dot + 1, w // dot + 1)) < float(cfg["proj_density"])).astype(np.uint8) * 255
    pattern = cv2.resize(dots, (w, h), interpolation=cv2.INTER_NEAREST)[:h, :w]
    x0, y0, x1, y1 = (float(v) for v in cfg["proj_area"])
    X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
    mask = np.zeros_like(pattern)
    mask[Y0:Y1, X0:X1] = 1
    pattern = pattern * mask
    if outline:                    # shows the area border while aiming; not drawn during capture
        cv2.rectangle(pattern, (X0, Y0), (max(X1 - 1, X0), max(Y1 - 1, Y0)), 255, max(2, dot))
    return pattern


class ProjectorWindow:
    """The projector is the second screen: a borderless full-screen window; on = random dots (inside the area only),
    off = black."""

    def __init__(self, root, cfg, outline=False):
        w, h = int(cfg["proj_w"]), int(cfg["proj_h"])
        self.top = tk.Toplevel(root)
        self.top.overrideredirect(True)
        self.top.geometry(f"{w}x{h}+{int(cfg['proj_x'])}+{int(cfg['proj_y'])}")
        self.top.configure(bg="black")
        self.label = tk.Label(self.top, bg="black", bd=0)
        self.label.pack(fill="both", expand=True)
        self.photo_on = ImageTk.PhotoImage(Image.fromarray(projector_pattern(cfg, outline)))
        self.photo_off = ImageTk.PhotoImage(Image.new("L", (w, h), 0))
        self.state = None

    def set(self, state):
        if state != self.state:
            self.state = state
            self.label.configure(image=self.photo_on if state == "on" else self.photo_off)

    def close(self):
        self.top.destroy()


class App:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.cfg = load_settings()
        # demo mode: synthetic JPEGs from tests/virtual_camera.py, estimated intrinsics, no real calibration,
        # settings are not saved
        self.demo = bool(getattr(args, "demo", False))
        if self.demo:
            # the virtual camera renders a 9x6, 25 mm board, independent of the real setting (11x8, 20 mm)
            self.cfg.update(photo_format="jpg", board_cols=9, board_rows=6, square_mm=25.0)
        self.intr = None
        self.session = None
        self.watcher = None
        self.folder = ""
        self.running = False
        self.q = queue.Queue()
        self.cap_q = queue.Queue()
        self.stop_evt = threading.Event()
        self.run_id = 0
        self.display_meas = None
        self.roi_mode = False
        self.reselect = False       # "Redraw ROI" was clicked in the details window
        self.preset_roi = tuple(float(v) for v in args.roi.split(",")) if args.roi else None
        self.drag = None
        self.drag_item = None
        self.geom = None
        self.tk_img = None
        self.projector = None
        self.ev_idx = 0
        self.refocus_stack = None
        self.refocus_img = None
        self.refocus_job = None
        self.fit_job = None
        self.delta_range = (0.0, 1.0)
        self.plan_shown = ""
        self.exporting = False
        self.proj_preview = None    # preview state of the "Projector" tab: "on" / "off" / None

        self._init_fonts()
        self._build_main()
        self._build_details()
        self._load_intrinsics()
        self._show_idle()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(100, self._drain)
        if args.folder:
            self._set_folder(os.path.abspath(args.folder))
        if args.autostart:
            root.after(300, lambda: self.start(ask=False))

    # ---------------------------------------------------------- fonts and main window
    def _init_fonts(self):
        make = lambda size, weight="normal": tkfont.Font(family=FAMILY, size=size, weight=weight)
        self.f_small, self.f_text, self.f_hint, self.f_action = make(10), make(11), make(14), make(30, "bold")
        # every spacing, row height and window size derives from the font line height. With fixed pixel values,
        # high-DPI scaling enlarges the text but not the widgets, and text gets clipped or overlaps
        self.lh = self.f_text.metrics("linespace")
        lh = self.lh
        style = ttk.Style()
        style.configure(".", font=self.f_text)
        style.configure("TButton", padding=(lh // 2, lh // 5))
        style.configure("TNotebook.Tab", padding=(lh, lh // 4))
        style.configure("Treeview", rowheight=int(lh * 1.5), font=self.f_text)
        style.configure("Treeview.Heading", font=self.f_text)

    def _build_main(self):
        r, lh = self.root, self.lh
        r.title("Light-Field Closed-Loop Capture")
        r.configure(bg=BG)
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        r.geometry(f"{min(lh * 62, sw - 40)}x{min(lh * 36, sh - 100)}+20+20")
        r.minsize(lh * 44, lh * 31)

        top = tk.Frame(r, bg=BG)
        top.pack(fill="x", padx=lh // 2, pady=lh // 2)
        self.folder_btn = ttk.Button(top, text="Choose folder", command=self.choose_folder)
        self.folder_btn.pack(side="left")
        self.calib_label = tk.Label(top, bg=BG, fg=VERDICT_COLORS["warn"][1], font=self.f_small)
        self.calib_label.pack(side="left", padx=lh)
        ttk.Button(top, text="Details", command=self.show_details).pack(side="right")
        self.run_btn = ttk.Button(top, text="Start", command=self.toggle_run)
        self.run_btn.pack(side="right", padx=(0, lh // 2))

        body = tk.Frame(r, bg=BG)
        body.pack(fill="both", expand=True, padx=lh // 2, pady=(0, lh // 2))
        body.columnconfigure(0, weight=3, uniform="col")
        body.columnconfigure(1, weight=2, uniform="col")
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, lh // 2))
        self.canvas = tk.Canvas(left, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        # this row appears when the set is complete, and during adaptive capture (Photo / Depth so far)
        self.view_bar = tk.Frame(left, bg=BG)
        self.view_var = tk.StringVar(value="photo")
        self.view_buttons = {}
        for key, text in (("photo", "Photo"), ("refocus", "Refocus"), ("depth", "Depth")):
            b = ttk.Radiobutton(self.view_bar, text=text, value=key, variable=self.view_var, style="Toolbutton",
                                command=self.redraw)
            b.pack(side="left", padx=(0, lh // 3))
            self.view_buttons[key] = b
        self.refocus_var = tk.StringVar()
        self.refocus_label = tk.Label(self.view_bar, textvariable=self.refocus_var, bg=BG, font=self.f_small)
        self.refocus_scale = ttk.Scale(self.view_bar, from_=0.0, to=1.0, orient="horizontal",
                                       command=self._on_refocus)

        p = tk.Frame(body, bg=PANEL)
        p.grid(row=0, column=1, sticky="nsew")
        self.panel = p
        pad = lh
        ring = lh // 2
        self.rail = tk.Canvas(p, height=ring * 3 + lh * 2, bg=PANEL, highlightthickness=0)
        self.rail.pack(side="bottom", fill="x", padx=pad, pady=pad)
        self.rail.bind("<Configure>", lambda e: self.draw_rail())
        self.l_stage = tk.Label(p, font=self.f_text, fg=MUTED, bg=PANEL, anchor="w")
        self.l_stage.pack(fill="x", padx=pad, pady=(pad, 0))
        self.l_action = tk.Label(p, font=self.f_action, fg=INK, bg=PANEL, anchor="w", justify="left")
        self.l_action.pack(fill="x", padx=pad, pady=(lh // 3, 0))
        self.l_hint = tk.Label(p, font=self.f_hint, fg=SUB, bg=PANEL, anchor="w", justify="left")
        self.l_hint.pack(fill="x", padx=pad, pady=(lh // 3, pad))
        self.l_verdict = tk.Label(p, font=self.f_text, bg=PANEL, anchor="w", justify="left",
                                  padx=lh // 2, pady=lh // 3)
        self.l_verdict.pack(fill="x", padx=pad)
        self.btn_row = tk.Frame(p, bg=PANEL)
        self.btn_row.pack(fill="x", padx=pad, pady=(lh // 2, 0))
        self.btn_accept = ttk.Button(self.btn_row, text="Accept this photo anyway", command=self.force_accept)
        self.btn_skip = ttk.Button(self.btn_row, text="Skip extra views and finish", command=self.finish_set)
        self.btn_export = ttk.Button(self.btn_row, text="Export results (GIF / video / depth)", command=self.export)
        p.bind("<Configure>", self._on_panel_resize)

    def _on_panel_resize(self, e):
        wrap = max(e.width - 3 * self.lh, 100)
        for label in (self.l_action, self.l_hint, self.l_verdict):
            label.configure(wraplength=wrap)
        self._schedule_fit()

    def _schedule_fit(self):
        if self.fit_job is None:
            self.fit_job = self.root.after_idle(self._fit_action)

    def _fit_action(self):
        """The action font follows the content: reduced step by step when the panel is too small, so the reason and
        the buttons always stay visible."""
        self.fit_job = None
        lh = self.lh
        avail = self.panel.winfo_height() - self.rail.winfo_reqheight() - 2 * lh
        gaps = 2 * lh + lh // 3 * 2 + lh // 2           # pady between the rows
        for size in ACTION_SIZES:
            self.f_action.configure(size=size)
            self.root.update_idletasks()
            need = sum(w.winfo_reqheight() for w in (self.l_stage, self.l_action, self.l_hint, self.l_verdict))
            need += sum(b.winfo_reqheight() + lh // 4 for b in self.btn_row.pack_slaves())
            if need + gaps <= avail:
                break

    # ---------------------------------------------------------- details window
    def _build_details(self):
        lh = self.lh
        d = tk.Toplevel(self.root)
        d.title("Details")
        d.withdraw()
        d.protocol("WM_DELETE_WINDOW", d.withdraw)
        d.geometry(f"{lh * 48}x{lh * 30}")
        self.det = d
        nb = ttk.Notebook(d)
        nb.pack(fill="both", expand=True, padx=lh // 2, pady=lh // 2)
        self.det_nb = nb
        pad = lh // 2
        tab_check, tab_plan, tab_log, tab_set, tab_proj = (ttk.Frame(nb, padding=pad) for _ in range(5))
        nb.add(tab_check, text="Last photo")
        nb.add(tab_plan, text="Plan")
        nb.add(tab_log, text="Log")
        nb.add(tab_set, text="Settings")
        nb.add(tab_proj, text="Projector")

        self.last_var = tk.StringVar(value="No photo yet")
        ttk.Label(tab_check, textvariable=self.last_var).pack(anchor="w", pady=(0, pad))
        row = ttk.Frame(tab_check)
        row.pack(side="bottom", fill="x", pady=(pad, 0))
        ttk.Button(row, text="Discard last photo", command=self.void_last).pack(side="left", padx=(0, pad))
        ttk.Button(row, text="Restart this set", command=self.restart_set).pack(side="left")
        m = self.f_text.measure
        tv = ttk.Treeview(tab_check, columns=("value", "thr", "res"), show="tree headings")
        tv.heading("#0", text="Check")
        tv.heading("value", text="Measured")
        tv.heading("thr", text="Required")
        tv.heading("res", text="Result")
        tv.column("#0", width=m("Sharpness (chessboard)") + lh * 2, stretch=False)
        tv.column("value", width=m("99.99 mm (target 99.99, error +0.00)") + lh, stretch=True)
        tv.column("thr", width=m("nominal 1.25 +/-15%") + lh, stretch=False)
        tv.column("res", width=m("Result") + lh, stretch=False, anchor="center")
        for tag, color in (("ok", "#137333"), ("bad", "#b3261e"), ("warn", "#8a6100"), ("na", MUTED)):
            tv.tag_configure(tag, foreground=color)
        tv.pack(fill="both", expand=True)
        self.checks = tv

        row = ttk.Frame(tab_plan)
        row.pack(fill="x", pady=(0, pad))
        for text, cmd in (("Redraw ROI", self.reselect_roi), ("Re-plan", self.replan), ("Check for extra views", self.review),
                          ("Scout disparity", lambda: self._show_view("disp")), ("Confidence", lambda: self._show_view("conf"))):
            ttk.Button(row, text=text, command=cmd).pack(side="left", padx=(0, pad))
        self.plan_text = tk.Text(tab_plan, wrap="word", font=self.f_text, state="disabled", relief="flat", padx=pad)
        self.plan_text.pack(fill="both", expand=True)

        self.log = tk.Text(tab_log, wrap="word", font=self.f_small, state="disabled", relief="flat", padx=pad)
        sb = ttk.Scrollbar(tab_log, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        for level, color in LOG_COLORS.items():
            self.log.tag_configure(level, foreground=color)

        self.setting_vars = {}
        self._build_settings(tab_set)
        self._build_projector_tab(tab_proj)

    @staticmethod
    def _show_value(key, v):
        return ",".join(f"{x:g}" for x in v) if key == "proj_area" else str(v)

    def _build_projector_tab(self, parent):
        pad = self.lh // 3
        ttk.Label(parent, text="Connect the projector as the computer's second screen, fixed next to the rail; it must not "
                               "move during capture. First tick projected-texture mode in the Settings tab.",
                  wraplength=self.lh * 40, foreground=MUTED).grid(row=0, column=0, columnspan=2, sticky="w",
                                                                  pady=(0, pad))
        for i, (key, label, typ) in enumerate(PROJ_FIELDS, start=1):
            ttk.Label(parent, text=label).grid(row=i, column=0, sticky="w", pady=pad, padx=(0, self.lh))
            var = tk.StringVar(value=self._show_value(key, self.cfg[key]))
            ttk.Entry(parent, textvariable=var, width=18, font=self.f_text).grid(row=i, column=1, sticky="w")
            self.setting_vars[key] = var
        f = ttk.Frame(parent)
        f.grid(row=len(PROJ_FIELDS) + 1, column=0, columnspan=2, sticky="w", pady=(self.lh, 0))
        ttk.Button(f, text="Preview dots (with frame)", command=lambda: self.preview_projector("on")).pack(side="left",
                                                                                              padx=(0, pad))
        ttk.Button(f, text="All black", command=lambda: self.preview_projector("off")).pack(side="left", padx=(0, pad))
        ttk.Button(f, text="End preview", command=lambda: self.preview_projector(None)).pack(side="left", padx=(0, pad))
        ttk.Button(f, text="Save settings", command=self.save_settings_clicked).pack(side="left")
        ttk.Label(parent, text="Aiming: click Preview, adjust the projector position and focus, then edit the projection "
                               "area so the dots fall on the objects only, not on the chessboard. Dots of 2-3 photo pixels work best.",
                  wraplength=self.lh * 40, foreground=MUTED).grid(row=len(PROJ_FIELDS) + 2, column=0, columnspan=2,
                                                                  sticky="w", pady=(self.lh, 0))

    def _build_settings(self, parent):
        pad = self.lh // 3
        for i, (key, label, typ) in enumerate(SETTING_FIELDS):
            ttk.Label(parent, text=label).grid(row=i, column=0, sticky="w", pady=pad, padx=(0, self.lh))
            if typ is bool:
                var = tk.BooleanVar(value=bool(self.cfg[key]))
                ttk.Checkbutton(parent, variable=var).grid(row=i, column=1, sticky="w")
            elif key in CHOICES:
                var = tk.StringVar(value=str(self.cfg[key]))
                ttk.Combobox(parent, textvariable=var, values=CHOICES[key], state="readonly", width=10,
                             font=self.f_text).grid(row=i, column=1, sticky="w")
            else:
                var = tk.StringVar(value=str(self.cfg[key]))
                ttk.Entry(parent, textvariable=var, width=44 if typ is str else 12, font=self.f_text).grid(
                    row=i, column=1, sticky="w")
            self.setting_vars[key] = var
        f = ttk.Frame(parent)
        f.grid(row=len(SETTING_FIELDS), column=0, columnspan=2, sticky="w", pady=(self.lh, 0))
        ttk.Button(f, text="Save settings", command=self.save_settings_clicked).pack(side="left", padx=(0, pad))
        ttk.Button(f, text="Choose intrinsics file", command=self.browse_intrinsics).pack(side="left")

    def show_details(self):
        self.det.deiconify()
        self.det.lift()

    def _show_view(self, mode):
        self.view_var.set(mode)
        self.redraw()

    # ---------------------------------------------------------- folder and start
    def _set_folder(self, folder):
        self.folder = folder
        self.folder_btn.configure(text=os.path.basename(folder) or folder)

    def choose_folder(self):
        d = filedialog.askdirectory(title="Choose this set's own folder (also the EOS Utility destination)",
                                    initialdir=DATA_DIR, mustexist=False)
        if d:
            os.makedirs(d, exist_ok=True)
            self._set_folder(os.path.normpath(d))

    @staticmethod
    def _too_broad(folder):
        """data root, project root, calibration folder: they hold other photos and cannot be a capture folder."""
        f = os.path.normcase(os.path.abspath(folder))
        roots = {os.path.normcase(os.path.abspath(p)) for p in (DATA_DIR, PROJECT_DIR, CALIB_DIR)}
        return f in roots or "calibration" in os.path.basename(f)

    def _load_intrinsics(self):
        if self.demo:
            self.intr = Intrinsics.approx()
            self.calib_label.configure(text="Demo mode: synthetic photos, estimated intrinsics")
            return
        p = resolve_path(self.cfg["intrinsics_path"])
        if os.path.exists(p):
            try:
                self.intr = Intrinsics.load(p)
                self.calib_label.configure(text="")
                return
            except (OSError, KeyError, ValueError) as e:
                self._log("bad", f"Cannot read the intrinsics file: {e}")
        self.intr = Intrinsics.approx()
        self.calib_label.configure(text="Not calibrated - positions are only estimates")

    def toggle_run(self):
        if self.running:
            self.stop()
        else:
            self.start()

    def _ask_replay(self, has_session, ask):
        """Returns True to process existing photos, False to watch only new ones, None to not start."""
        if self.args.replay:
            return True
        if not ask:
            return False
        if has_session:
            return messagebox.askyesnocancel("This folder has a previous session",
                                             "Yes: continue where it stopped\nNo: start over (existing photos are kept)")
        n = len(list_images(self.folder, self.cfg["recursive"], self.cfg["photo_format"]))
        if n:
            return messagebox.askyesnocancel("Folder already has photos", f"{n} files already there.\n\n"
                                             "Yes: process them in order\nNo: ignore them, watch only new photos")
        return False

    def start(self, ask=True, force_new=False):
        if not self.folder:
            self.choose_folder()
            if not self.folder:
                return
        if self._too_broad(self.folder):
            messagebox.showinfo("Please use a dedicated folder",
                                "The data folder itself cannot be used: it holds the calibration photos, which would mix "
                                "with this set and confuse the log.\n\nClick \"Choose folder\" and create a new folder "
                                "under data for this set, "
                                "e.g. S1_run1; set the EOS Utility destination to it as well.")
            self.folder = ""
            self.folder_btn.configure(text="Choose folder")
            return
        self.stop()
        self.proj_preview = None        # starting a capture ends the projector preview; the session controls it now
        os.makedirs(self.folder, exist_ok=True)
        self._load_intrinsics()
        prev_path = os.path.join(self.folder, LOG_DIRNAME, "session.json")
        prev = None
        if os.path.exists(prev_path):
            try:
                with open(prev_path, "r", encoding="utf-8") as f:
                    prev = json.load(f)
            except (OSError, json.JSONDecodeError):
                prev = None
        replay = False if force_new else self._ask_replay(prev is not None, ask)
        if replay is None:
            return
        if prev:
            # keep a backup of the old record so starting over does not overwrite it
            stamp = time.strftime("%Y%m%d_%H%M%S")
            shutil.copy2(prev_path, prev_path.replace("session.json", f"session_backup_{stamp}.json"))

        self.session = CaptureSession(self.folder, self.cfg, self.intr)
        self.ev_idx = 0
        self.display_meas = None
        self.refocus_stack = self.refocus_img = None
        self.view_var.set("photo")
        if replay and prev:
            # replay: the same photos go through the state machine in the same order, manual actions too
            self.session.overrides = prev.get("overrides", self.session.overrides)
            if prev.get("roi"):
                self.session.roi = tuple(prev["roi"])
        if self.preset_roi:
            self.session.roi, self.preset_roi = self.preset_roi, None
        self.session._update_instruction()
        self.session.save()

        self.run_id += 1
        self.stop_evt = threading.Event()
        self.cap_q = queue.Queue()
        self.watcher = FolderWatcher(self.folder, self.cfg["stable_s"], self.cfg["raw_wait_s"],
                                     self.cfg["recursive"], ignore_existing=not replay,
                                     kind=self.cfg["photo_format"])
        for fn in (self._watch_loop, self._measure_loop):
            threading.Thread(target=fn, args=(self.run_id, self.stop_evt, self.cap_q), daemon=True).start()
        self.running = True
        self.run_btn.configure(text="Stop")
        self._log("info", f"Watching {self.folder}" + (" (processing existing photos)" if replay else ""))
        self.refresh()

    def stop(self):
        self.stop_evt.set()
        self.watcher = None
        self.running = False
        self.run_btn.configure(text="Start")
        self._close_projector()

    def restart_set(self):
        if self.session and messagebox.askyesno("Restart this set", "Start the decisions over; photos taken so far "
                                                "stay in the folder but are no longer used. Continue?"):
            self.start(ask=False, force_new=True)

    def on_close(self):
        self.stop_evt.set()
        self._close_projector()
        self.root.destroy()

    # ---------------------------------------------------------- background threads (never touch Tk)
    def _watch_loop(self, run_id, stop_evt, cap_q):
        watcher = self.watcher
        shown = []
        while not stop_evt.is_set():
            try:
                ready, late = watcher.poll()
                if watcher.waiting != shown:
                    shown = watcher.waiting
                    if shown:
                        self.q.put(("status", run_id, f"{shown[0]} transferring, will be analysed when complete..."))
                for cap in ready:
                    cap_q.put(cap)
                    self.q.put(("status", run_id, f"Received {os.path.basename(cap['path'])}, analysing..."))
                for _, raw in late:
                    self.q.put(("late_raw", run_id, raw))
            except Exception:
                self.q.put(("error", run_id, traceback.format_exc()))
            stop_evt.wait(float(self.cfg["poll_s"]))

    def _measure_loop(self, run_id, stop_evt, cap_q):
        session = self.session
        while not stop_evt.is_set():
            try:
                cap = cap_q.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                m = measure_photo(cap["path"], session.intr, session.cfg, cap["raw"])
                self.q.put(("meas", run_id, m))
            except Exception:
                self.q.put(("error", run_id, traceback.format_exc()))

    def _run_bg(self, kind, job):
        run_id = self.run_id

        def work():
            try:
                self.q.put((kind, run_id, job()))
            except Exception:
                self.q.put((kind + "_failed", run_id, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------- main thread: handle results
    def _drain(self):
        changed = False
        try:
            while True:
                kind, run_id, payload = self.q.get_nowait()
                if run_id != self.run_id:
                    continue       # left over from a previous run
                changed |= self._handle(kind, payload)
        except queue.Empty:
            pass
        if changed:
            self.refresh()
        self.root.after(100, self._drain)

    def _handle(self, kind, payload):
        S = self.session
        if kind == "status":
            self.l_verdict.configure(text=payload, bg=PANEL, fg=MUTED)
            return False
        if kind == "error":
            self._log("bad", payload)
            return False
        if S is None:
            return False
        if kind == "meas":
            if payload.preview is not None:
                self.display_meas = payload
                self.view_var.set("photo")
            self._actions(S.handle(payload))
        elif kind == "late_raw":
            S.attach_raw(payload)
        elif kind == "plan":
            self._actions(S.apply_planning(payload))
        elif kind == "review":
            self._actions(S.apply_review(payload))
            self._setup_refocus()
        elif kind == "decide":
            self._actions(S.apply_decision(payload))
        elif kind in ("plan_failed", "review_failed", "decide_failed"):
            self._actions(S.fail_busy(payload))
        elif kind == "export":
            self._export_done()
            self._log("ok", f"Export finished: {payload['folder']}")
            try:
                os.startfile(payload["folder"])
            except (AttributeError, OSError):
                pass
        elif kind == "export_failed":
            self._export_done()
            self._log("bad", "Export failed: " + payload)
            messagebox.showerror("Export results", payload.strip().splitlines()[-1])
        return True

    def _actions(self, actions):
        for a in actions:
            if a == "need_plan":
                self._run_bg("plan", self.session.planning_job())
            elif a == "need_review":
                self._run_bg("review", self.session.review_job())
            elif a == "need_decide":
                self._run_bg("decide", self.session.decide_job())
            elif a in ("beep_ok", "beep_bad") and self.cfg["beep"]:
                beep("ok" if a == "beep_ok" else "bad")

    def _log(self, level, text, stamp=None):
        self.log.configure(state="normal")
        self.log.insert("end", f"[{stamp or time.strftime('%H:%M:%S')}] {text}\n", level)
        self.log.see("end")
        self.log.configure(state="disabled")

    # ---------------------------------------------------------- buttons
    def force_accept(self):
        if self.session:
            err, actions = self.session.force_accept_last()
            if err:
                messagebox.showinfo("Accept last photo", err)
            self._actions(actions)
            self.refresh()

    def finish_set(self):
        if self.session:
            err = self.session.finish()
            if err:
                messagebox.showinfo("Finish this set", err)
            elif self.session.state == "reviewing":
                self._run_bg("review", self.session.review_job())
            self.refresh()

    def export(self):
        if not self.session or self.exporting:
            return
        try:
            job = lf_export.export_job(self.session)
        except ValueError as e:
            messagebox.showinfo("Export results", str(e))
            return
        self.exporting = True
        self.btn_export.configure(text="Exporting... (about 1 minute)")
        self.btn_export.state(["disabled"])
        self._log("info", "Export started: refocus sweep GIF / MP4, parallax animation, depth map, point cloud")
        self._run_bg("export", job)

    def _export_done(self):
        self.exporting = False
        self.btn_export.configure(text="Export results (GIF / video / depth)")
        self.btn_export.state(["!disabled"])

    def void_last(self):
        if self.session:
            err = self.session.void_last()
            if err:
                messagebox.showinfo("Discard last photo", err)
            self.refresh()

    def reselect_roi(self):
        if self.session and self.display_meas is not None:
            self.reselect = True
            self.view_var.set("photo")
            self.refresh()

    def replan(self):
        if self.session:
            err = self.session.replan()
            if err:
                messagebox.showinfo("Re-plan", err)
            else:
                self._run_bg("plan", self.session.planning_job())
            self.refresh()

    def review(self):
        if self.session:
            err = self.session.request_review()
            if err:
                messagebox.showinfo("Check for extra views", err)
            else:
                self._run_bg("review", self.session.review_job(allow_extra=True))
            self.refresh()

    def browse_intrinsics(self):
        p = filedialog.askopenfilename(title="Choose intrinsics file", filetypes=[("JSON", "*.json")], parent=self.det)
        if p:
            self.setting_vars["intrinsics_path"].set(os.path.normpath(p))

    def _settings_from_form(self):
        new = dict(self.cfg)
        for key, label, typ in SETTING_FIELDS + PROJ_FIELDS:
            v = self.setting_vars[key].get()
            if typ == "area":
                a = [float(x) for x in str(v).replace("\uff0c", ",").split(",")]
                if len(a) != 4 or not (0 <= a[0] < a[2] <= 1 and 0 <= a[1] < a[3] <= 1):
                    raise ValueError(f"{label}: write x0,y0,x1,y1, all between 0 and 1, with x0 < x1 and y0 < y1")
                new[key] = a
            else:
                new[key] = bool(v) if typ is bool else typ(v)
        return new

    def preview_projector(self, state):
        """For aiming the projector: state "on" shows the dots with a frame, "off" black, None ends the preview and
        hands the projector back to the capture."""
        self._close_projector()
        self.proj_preview = state
        if state is not None:
            try:
                cfg = self._settings_from_form()
            except (ValueError, tk.TclError) as e:
                messagebox.showerror("Invalid setting", str(e), parent=self.det)
                self.proj_preview = None
                return
            self.projector = ProjectorWindow(self.root, cfg, outline=True)
            self.projector.set(state)
        elif self.session:
            self._update_projector(self.session.instr)

    def save_settings_clicked(self):
        if self.demo:
            messagebox.showinfo("Demo mode", "Settings are not saved in demo mode, so the real settings stay intact.",
                                parent=self.det)
            return
        try:
            new = self._settings_from_form()
        except (ValueError, tk.TclError) as e:
            messagebox.showerror("Invalid setting", str(e), parent=self.det)
            return
        locked = [k for k in LOCKED_KEYS if new[k] != self.cfg[k]]
        self.cfg = new
        save_settings(new)
        if self.projector is not None:          # pattern parameters may have changed: rebuild
            self._close_projector()
            if self.proj_preview:
                self.preview_projector(self.proj_preview)
        self._load_intrinsics()
        if self.session:
            self.session.update_cfg(new)
            if locked:
                messagebox.showinfo("Settings", "Chessboard and turn settings take effect the next time you click "
                                "\"Start\".", parent=self.det)
        self._log("info", "Settings saved")
        self.refresh()

    # ---------------------------------------------------------- ROI drawing
    def _on_press(self, e):
        if self.roi_mode and self.geom is not None:
            self.drag = (e.x, e.y)
            self.drag_item = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="#ffeb3b", width=2, dash=(5, 3))

    def _on_drag(self, e):
        if self.drag:
            self.canvas.coords(self.drag_item, self.drag[0], self.drag[1], e.x, e.y)

    def _on_release(self, e):
        if not self.drag:
            return
        ox, oy, sc, w, h = self.geom
        xs = sorted(((self.drag[0] - ox) / sc / w, (e.x - ox) / sc / w))
        ys = sorted(((self.drag[1] - oy) / sc / h, (e.y - oy) / sc / h))
        self.drag = None
        x0, x1 = max(xs[0], 0.0), min(xs[1], 1.0)
        y0, y1 = max(ys[0], 0.0), min(ys[1], 1.0)
        if x1 - x0 < 0.02 or y1 - y0 < 0.02:
            self.redraw()
            return
        S = self.session
        replan = self.reselect and S.rail is not None
        self.reselect = False
        self._actions(S.set_roi((x0, y0, x1, y1)))
        if replan:
            self.replan()
        self.refresh()

    # ---------------------------------------------------------- refocus preview
    def _setup_refocus(self):
        res = self.session.review
        if not res or res.get("refocus") is None:
            return
        self.refocus_stack = res["refocus"]
        self.delta_range = res["delta_range"]
        lo, hi = self.delta_range
        self.refocus_scale.set(float(np.clip((res["delta_focus"] - lo) / max(hi - lo, 1e-6), 0, 1)))
        self._do_refocus()

    def _on_refocus(self, _):
        if self.refocus_stack is not None and self.refocus_job is None:
            self.refocus_job = self.root.after(40, self._do_refocus)

    def _do_refocus(self):
        self.refocus_job = None
        if self.refocus_stack is None:
            return
        lo, hi = self.delta_range
        delta = lo + float(self.refocus_scale.get()) * (hi - lo)
        self.refocus_img = self.refocus_stack.refocus(delta)
        self.refocus_var.set(f"Focus {self.refocus_stack.f / delta:.0f} mm")
        if self.view_var.get() == "refocus":
            self.redraw()

    # ---------------------------------------------------------- display
    def _show_idle(self):
        self.l_stage.configure(text="")
        self.l_action.configure(text="Choose a folder, then click Start")
        self.l_hint.configure(text="Use the same folder as the EOS Utility destination")
        self.l_verdict.configure(text="", bg=PANEL)

    def refresh(self):
        S = self.session
        if S is None:
            return
        for t, level, text in S.events[self.ev_idx:]:
            self._log(level, text, t)
        self.ev_idx = len(S.events)

        ins = S.instr
        self.l_stage.configure(text=ins["title"])
        self.l_action.configure(text=ins["action"])
        self.l_hint.configure(text=ins["hint"])
        bg, fg = VERDICT_COLORS.get(ins["level"], (PANEL, MUTED))
        self.l_verdict.configure(text=ins["verdict"], bg=bg, fg=fg)

        self.roi_mode = S.state == "need_roi" or self.reselect
        self.canvas.configure(cursor="crosshair" if self.roi_mode else "arrow")
        self._toggle(self.btn_accept, S.can_force_last())
        adaptive_capture = S.adaptive and S.state == "capture"
        self.btn_skip.configure(text="Finish now (stop adding views)" if adaptive_capture else "Skip extra views and finish")
        self._toggle(self.btn_skip, S.state == "capture_extra" or adaptive_capture)
        self._toggle(self.btn_export, S.state == "done" and S.rail is not None)
        self._update_view_bar()
        self._update_projector(ins)
        self._update_details()
        self.draw_rail()
        self.redraw()
        self._schedule_fit()

    def _toggle(self, btn, show):
        if show:
            btn.pack(side="top", anchor="w", pady=(0, self.lh // 4))     # stacked vertically so narrow windows work
        else:
            btn.pack_forget()

    def _update_view_bar(self):
        S = self.session
        done = self.refocus_stack is not None and S.state == "done"
        live = S.adaptive and S.adapt_cons is not None and S.state in ("capture", "deciding")
        if done or live:
            self.view_bar.pack(fill="x", pady=(self.lh // 3, 0))
            if done:
                self.view_buttons["refocus"].pack(side="left", padx=(0, self.lh // 3), after=self.view_buttons["photo"])
                self.refocus_scale.pack(side="left", fill="x", expand=True, padx=self.lh // 2)
                self.refocus_label.pack(side="left")
            else:
                # during adaptive capture: the depth map of the views so far, refreshed after every decision
                for w in (self.view_buttons["refocus"], self.refocus_scale, self.refocus_label):
                    w.pack_forget()
                if self.view_var.get() == "refocus":
                    self.view_var.set("photo")
        else:
            self.view_bar.pack_forget()

    def _update_projector(self, ins):
        if self.proj_preview is not None:       # aiming the projector: do not switch it with the capture yet
            return
        want = ins.get("projector")
        if want is None:
            self._close_projector()
            return
        if self.projector is None:
            self.projector = ProjectorWindow(self.root, self.cfg)
        self.projector.set(want)

    def _close_projector(self):
        if self.projector is not None:
            self.projector.close()
            self.projector = None

    def _update_details(self):
        S = self.session
        tv = self.checks
        tv.delete(*tv.get_children())
        if S.shots:
            shot = S.shots[-1]
            self.last_var.set(f"{shot['file']}   analysed in {shot.get('analysis_s') or 0:.2f} s")
            for c in shot.get("checks", []):
                tv.insert("", "end", text=c["name"], values=(c["value"], c["thr"], RESULT_MARK[c["res"]]),
                          tags=(c["res"],))
        text = S.describe()
        if text != self.plan_shown:
            self.plan_shown = text
            self.plan_text.configure(state="normal")
            self.plan_text.delete("1.0", "end")
            self.plan_text.insert("1.0", text)
            self.plan_text.configure(state="disabled")

    def draw_rail(self):
        """Rail progress (in mm): filled dot = taken (at its measured position), hollow dot = still to take, yellow
        ring = current target, blue triangle = camera now, red stretch = adaptive gap that still needs a view (light red: only if the depth has not converged).
        Sizes follow the line height; the text has its own row,
        with the travel at both ends and the current position in the middle, so nothing overlaps."""
        c = self.rail
        c.delete("all")
        S = self.session
        if S is None:
            return
        lh = self.lh
        ring = lh // 2
        dot = max(3, ring // 2)
        W = max(c.winfo_width(), lh * 12)
        x0, x1 = ring + 2, W - ring - 2
        y = ring + 2
        y_mark = y + ring + 2
        y_text = y_mark + ring + lh // 2
        total = max(S.total_mm(), 1e-6)

        def X(mm):
            return x0 + (x1 - x0) * float(np.clip(mm / total, 0, 1))

        def hollow(mm):
            xx = X(mm)
            c.create_oval(xx - dot, y - dot, xx + dot, y + dot, fill=PANEL, outline="#9a9a9a")

        c.create_line(x0, y, x1, y, width=max(2, dot // 2), fill="#c8c8c8")
        for a, b, must in S.adapt_gaps if S.state in ("capture", "deciding") else ():
            # adaptive: red = a view will certainly go here; light red = over the strict limit, skipped if the depth
            # converges first
            c.create_line(X(a), y, X(b), y, width=max(3, dot), fill="#e53935" if must else "#f2a8a8")
        for ti in S.order:
            t = S.targets[ti]
            if S._complete(ti):
                s = S._target_s(ti)
                xx = X(s if s is not None else t["mm"])
                c.create_oval(xx - dot, y - dot, xx + dot, y + dot, fill="#2e7d32", outline="#2e7d32")
            else:
                hollow(t["mm"])
        for mm in S.future_targets():
            hollow(mm)
        target = S.instr.get("target_mm")
        if target is not None and S.instr["state"] in ("capture", "capture_extra"):
            xx = X(target)
            c.create_oval(xx - ring, y - ring, xx + ring, y + ring, outline="#f9a825", width=max(2, dot // 2))
        caption = ""
        if S.last_pos is not None:
            xx = X(S.last_pos)
            c.create_polygon(xx, y_mark, xx - ring * 0.7, y_mark + ring, xx + ring * 0.7, y_mark + ring, fill="#1565c0")
            caption = f"now {S.last_pos:.1f} mm"
        c.create_text(x0, y_text, text="0 mm", font=self.f_small, fill=MUTED, anchor="w")
        c.create_text(x1, y_text, text=f"{total:.0f} mm", font=self.f_small, fill=MUTED, anchor="e")
        c.create_text((x0 + x1) / 2, y_text, text=caption, font=self.f_small, fill="#1565c0")

    @staticmethod
    def _for_display(img):
        """Display brightness only. RAW decoding has no auto brightness (the brightness check needs raw values), so
        photos would look under-exposed."""
        gain = min(230.0 / max(float(np.percentile(img[::4, ::4], 99.5)), 1.0), 4.0)
        if gain < 1.1:
            return img
        return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    def redraw(self):
        c = self.canvas
        c.delete("all")
        S = self.session
        mode = self.view_var.get()
        img, is_photo = None, False
        if mode == "photo" and self.display_meas is not None:
            m = self.display_meas
            img = self._for_display(m.preview).copy()
            pts = m.corners_in_preview()
            if pts is not None:
                for p in pts:
                    cv2.circle(img, (int(round(p[0])), int(round(p[1]))), 2, (0, 255, 0), -1, cv2.LINE_AA)
            is_photo = True
        elif mode == "disp" and S and S.scout and "vis" in S.scout:
            img = S.scout["vis"]
        elif mode in ("conf", "depth") and S and ((S.review and S.review["cons"]) or S.adapt_cons):
            cons = S.review["cons"] if S.review and S.review["cons"] else S.adapt_cons
            img = cons[mode + "_vis"]
        elif mode == "refocus" and self.refocus_img is not None:
            img = self._for_display(self.refocus_img)

        cw, ch = c.winfo_width(), c.winfo_height()
        if img is None:
            self.geom = None
            text = "Waiting for a photo" if mode == "photo" else "No result yet"
            c.create_text(cw / 2, ch / 2, text=text, fill="#8a8a8a", font=self.f_hint)
            return
        h, w = img.shape[:2]
        sc = min(cw / w, ch / h)
        nw, nh = max(int(w * sc), 1), max(int(h * sc), 1)
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        interp = cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(img, (nw, nh), interpolation=interp), cv2.COLOR_BGR2RGB)
        self.tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        c.create_image(ox, oy, anchor="nw", image=self.tk_img)
        self.geom = (ox, oy, sc, w, h)
        roi = S.roi if S else None
        if is_photo and roi and not self.roi_mode:
            c.create_rectangle(ox + roi[0] * nw, oy + roi[1] * nh, ox + roi[2] * nw, oy + roi[3] * nh,
                               outline="#ffeb3b", width=2)


def main():
    ap = argparse.ArgumentParser(description="Light-field closed-loop capture - online guidance GUI")
    ap.add_argument("--folder", help="capture folder (the EOS Utility destination)")
    ap.add_argument("--autostart", action="store_true", help="start watching right away")
    ap.add_argument("--replay", action="store_true", help="process the photos already in the folder")
    ap.add_argument("--roi", help="preset ROI: x0,y0,x1,y1 (normalized 0-1)")
    ap.add_argument("--demo", action="store_true", help="demo mode: synthetic JPEGs from tests/virtual_camera.py")
    args = ap.parse_args()
    try:
        # on high-DPI screens let Tk use real pixels so text stays crisp
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (ImportError, AttributeError, OSError):
        pass
    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
