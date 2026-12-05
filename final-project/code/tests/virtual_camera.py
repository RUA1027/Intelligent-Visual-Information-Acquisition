# -*- coding: utf-8 -*-
"""
Virtual camera: rehearse the whole capture without a camera.
It plays operator, camera and EOS Utility at once: it reads the latest instruction from the session.json written by
lf_capture_gui, "cranks" the synthetic rail, renders a photo and writes it to the folder in two parts (like a file
growing during a WiFi transfer).

Usage (two terminals, both in the code folder):
  python lf_capture_gui.py --folder ../data/_sim_demo --autostart --demo
  python tests/virtual_camera.py --folder ../data/_sim_demo --faults 4:turns=1,6:blur=15,8:gain=1.1,10:occlude=1

--faults injects faults by photo number: turns = extra turns, blur = motion blur in pixels, gain = brightness factor,
occlude = cover the chessboard. Synthetic photos only test the program flow; they are not experimental data.
"""

import argparse
import json
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from lf_common import LOG_DIRNAME, Intrinsics  # noqa: E402
from synth_scene import SynthScene  # noqa: E402

SHOOT_STATES = ("scout_start", "scout_end", "capture", "capture_extra")


def parse_faults(text):
    faults = {}
    for item in filter(None, (text or "").split(",")):
        n, kv = item.split(":")
        key, value = kv.split("=")
        faults.setdefault(int(n), {})[key] = float(value)
    return faults


def main():
    ap = argparse.ArgumentParser(description="Virtual camera")
    ap.add_argument("--folder", required=True)
    ap.add_argument("--faults", default="")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds to wait before each shot")
    ap.add_argument("--pitch", type=float, default=1.23, help="true mm per turn of the synthetic rail")
    ap.add_argument("--depths", default="450,520,600", help="depths of the foreground objects (mm)")
    # with ss=1 the rendering aliasing pushes the chessboard orientation noise to 0.3 deg, which looks like
    # "the camera turned"; 2x supersampling is close to real photos
    ap.add_argument("--ss", type=int, default=2, help="render supersampling; larger is slower and closer to real photos")
    args = ap.parse_args()

    # render with the same intrinsics as the GUI's "uncalibrated estimate", so it works without calibration
    K = Intrinsics.approx().for_size((2400, 1600))[0]
    depths = tuple(float(v) for v in args.depths.split(","))
    sc = SynthScene(size=(2400, 1600), f=K[0, 0], depths=depths, pitch_true=args.pitch, ss=args.ss)
    faults = parse_faults(args.faults)
    os.makedirs(args.folder, exist_ok=True)
    session_path = os.path.join(args.folder, LOG_DIRNAME, "session.json")
    print(f"Virtual camera ready, ground-truth ROI ~ {tuple(round(v, 2) for v in sc.roi_for_objects())}")

    turns, n = 0.0, 0
    while True:
        time.sleep(0.3)
        try:
            with open(session_path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if d["state"] == "done":
            print("Session done, virtual camera exits")
            return
        # do not shoot while the last photo is being analysed or the GUI is planning / waiting for the ROI
        if d["state"] not in SHOOT_STATES or len(d["shots"]) < n:
            continue
        ins = d["instruction"]
        time.sleep(args.delay)
        n += 1
        turns += ins["move_turns"]
        f = faults.get(n, {})
        turns += f.get("turns", 0)
        img = sc.render(turns, motion_blur=int(f.get("blur", 0)), gain=f.get("gain", 1.0),
                        occlude=bool(f.get("occlude", 0)), projector=ins.get("projector") == "on")
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        data = buf.tobytes()
        path = os.path.join(args.folder, f"IMG_{n:04d}.JPG")
        with open(path, "wb") as fh:
            fh.write(data[: len(data) // 2])
        time.sleep(0.5)
        with open(path, "ab") as fh:
            fh.write(data[len(data) // 2:])
        print(f"#{n:02d} crank {ins['move_turns']:+g} turns -> at turn {turns:g}, {os.path.basename(path)}"
              + (f"  injected {f}" if f else ""))


if __name__ == "__main__":
    main()
