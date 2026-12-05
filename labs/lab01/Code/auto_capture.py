r"""
Automatic exposure sweep capture for Lab1 (Gain = 0 dB, all auto off).

Every exposure is captured twice, first colour then raw:

  pass "color"  RGB8 from the camera (looks like the real scene)
                -> <us>_<frame>_color.png
  pass "raw"    linear raw BayerGB12, 16-bit (12-bit values x16)
                -> <us>_<frame>.png

Files go to  ..\Images\Gain=0 dB\Exposure_<us>us\  and per-frame statistics
are written to capture_log.csv.  Divide raw values by 16 to get the
original 12-bit DN values.

To collect dark frames: cap the lens and run with --dark,
data will go to  ..\Images\Dark_lenscap\.

Usage:
    python auto_capture.py                  colour + raw exposure sweep
    python auto_capture.py --dark           dark frames (cap the lens)
    python auto_capture.py --frames 50      frames per exposure (default 30)
    python auto_capture.py --no-check       skip the quick check

Close pylon Viewer before running (camera access is exclusive).
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2
from pypylon import genicam, pylon

EXPOSURES_US = [50, 100, 200, 400, 800, 1600, 3200, 6400,
                10000, 16000, 25000, 40000, 65000, 100000]
FRAMES_PER_EXPOSURE = 30
GAIN_DB = 0.0
GAMMA = 1.0
WARMUP_FRAMES = 3
QUICK_CHECK = True
DARK_MODE = False
PIXEL_FORMAT_COLOR = "RGB8"
PIXEL_FORMAT_RAW = "BayerGB12"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_ROOT = os.path.join(os.path.dirname(SCRIPT_DIR), "Images")


def saturation_level(pixel_format):
    if "12" in pixel_format:
        return 4095 << 4
    if "10" in pixel_format:
        return 1023 << 6
    return 255


def gain_dir():
    return "Gain={:g} dB".format(GAIN_DB)


def output_dir(exposure_us):
    if DARK_MODE:
        return os.path.join(IMAGES_ROOT, "Dark_lenscap")
    return os.path.join(IMAGES_ROOT, gain_dir(),
                        "Exposure_{:05d}us".format(exposure_us))


def log_path():
    log_name = "capture_log_dark.csv" if DARK_MODE else "capture_log.csv"
    if DARK_MODE:
        return os.path.join(IMAGES_ROOT, "Dark_lenscap", log_name)
    return os.path.join(IMAGES_ROOT, gain_dir(), log_name)


def open_camera():
    tl_factory = pylon.TlFactory.GetInstance()
    devices = tl_factory.EnumerateDevices()
    if not devices:
        return None
    camera = pylon.InstantCamera(tl_factory.CreateDevice(devices[0]))
    camera.Open()
    return camera


def configure_camera(camera):
    camera.UserSetSelector.SetValue("Default")
    camera.UserSetLoad.Execute()

    camera.ExposureAuto.SetValue("Off")
    camera.GainAuto.SetValue("Off")
    camera.Gain.SetValue(GAIN_DB)
    try:
        camera.Gamma.SetValue(GAMMA)
    except genicam.GenericException:
        pass
    try:
        camera.BalanceWhiteAuto.SetValue("Off")
        for selector in ("Red", "Green", "Blue"):
            camera.BalanceRatioSelector.SetValue(selector)
            camera.BalanceRatio.SetValue(1.0)
    except genicam.GenericException:
        pass

    camera.TriggerSelector.SetValue("FrameStart")
    camera.TriggerMode.SetValue("On")
    camera.TriggerSource.SetValue("Software")


def set_pixel_format(camera, pixel_format):
    if camera.IsGrabbing():
        camera.StopGrabbing()
    camera.PixelFormat.SetValue(pixel_format)
    applied = camera.PixelFormat.GetValue()
    camera.StartGrabbing(pylon.GrabStrategy_OneByOne)
    return applied


def grab_one(camera, pixel_format, timeout_ms=5000):
    camera.TriggerSoftware.Execute()
    result = camera.RetrieveResult(timeout_ms, pylon.TimeoutHandling_ThrowException)
    if not result.GrabSucceeded():
        error = "{} {}".format(result.ErrorCode, result.ErrorDescription)
        result.Release()
        raise RuntimeError(error)
    array = result.Array.copy()
    result.Release()
    if "12" in pixel_format:
        array = array.astype("uint16") << 4
    return array


def frame_stats(array, sat_level):
    mean_val = float(array.mean())
    max_val = int(array.max())
    sat_pct = float((array >= sat_level).mean() * 100.0)
    return mean_val, max_val, sat_pct


def save_png(path, array):
    ok, buffer = cv2.imencode(".png", array)
    if not ok:
        raise RuntimeError("PNG encoding failed for " + path)
    with open(path, "wb") as file:
        file.write(buffer.tobytes())


def quick_check(camera):
    pixel_format = set_pixel_format(camera, PIXEL_FORMAT_RAW)
    sat_level = saturation_level(pixel_format)
    print("\nQuick check: 1 raw frame per exposure, nothing is saved")
    print("{:>10}  {:>10}  {:>6}  {:>8}".format(
        "exposure", "mean", "max", "sat%"))
    for exposure_us in EXPOSURES_US:
        camera.ExposureTime.SetValue(float(exposure_us))
        time.sleep(0.2)
        applied = camera.ExposureTime.GetValue()
        if abs(applied - exposure_us) > 1.0:
            print("WARNING: exposure {} us was clamped to {} us".format(
                exposure_us, applied))
        for _ in range(WARMUP_FRAMES):
            grab_one(camera, pixel_format)
        raw = grab_one(camera, pixel_format)
        mean_val, max_val, sat_pct = frame_stats(raw, sat_level)
        print("{:>8}us  {:>10.2f}  {:>6}  {:>7.2f}%".format(
            exposure_us, mean_val, max_val, sat_pct))
        if exposure_us == EXPOSURES_US[0] and sat_pct > 50.0:
            print("WARNING: even the shortest exposure is heavily saturated.")
            print("Reduce the light intensity or close the aperture first.")
    reply = input("\nContinue with the full capture? [Y/n]: ").strip().lower()
    return reply in ("", "y", "yes")


def capture_pass(camera, pass_name, pixel_format, suffix, writer,
                 frames_per_exposure):
    pixel_format = set_pixel_format(camera, pixel_format)
    sat_level = saturation_level(pixel_format)
    print("=== {} pass ({}) ===".format(pass_name, pixel_format))
    total = len(EXPOSURES_US) * frames_per_exposure
    done = 0
    for index, exposure_us in enumerate(EXPOSURES_US):
        camera.ExposureTime.SetValue(float(exposure_us))
        time.sleep(0.2)
        folder = output_dir(exposure_us)
        os.makedirs(folder, exist_ok=True)
        for _ in range(WARMUP_FRAMES):
            grab_one(camera, pixel_format)
        for frame in range(frames_per_exposure):
            array = grab_one(camera, pixel_format)
            image = array
            if pass_name == "color" and array.ndim == 3:
                image = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
            filename = "{:05d}us_{:03d}{}.png".format(exposure_us, frame, suffix)
            path = os.path.join(folder, filename)
            save_png(path, image)
            mean_val, max_val, sat_pct = frame_stats(array, sat_level)
            writer.writerow([datetime.now().isoformat(timespec="seconds"),
                             pass_name, exposure_us, frame, path,
                             "{:.3f}".format(mean_val), max_val,
                             "{:.3f}".format(sat_pct)])
            done += 1
        print("[{:>2}/{}] {:>8} us saved, total {}/{} frames".format(
            index + 1, len(EXPOSURES_US), exposure_us, done, total))


def main():
    global DARK_MODE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dark", action="store_true",
                        help="capture dark frames, cap the lens")
    parser.add_argument("--frames", type=int, default=FRAMES_PER_EXPOSURE,
                        help="frames per exposure (default 30)")
    parser.add_argument("--no-check", action="store_true",
                        help="skip the quick check")
    arguments = parser.parse_args()
    DARK_MODE = DARK_MODE or arguments.dark
    frames_per_exposure = arguments.frames

    camera = open_camera()
    if camera is None:
        print("No camera found. Check the USB connection.")
        return 1
    try:
        configure_camera(camera)
        info = camera.GetDeviceInfo()
        print("Camera: {} ({})".format(info.GetModelName(), info.GetSerialNumber()))
        print("Gain: {} dB, Gamma: {}".format(
            camera.Gain.GetValue(), camera.Gamma.GetValue()))

        camera.StartGrabbing(pylon.GrabStrategy_OneByOne)
        if QUICK_CHECK and not arguments.no_check and not quick_check(camera):
            print("Aborted.")
            return 0

        os.makedirs(os.path.dirname(log_path()), exist_ok=True)
        with open(log_path(), "w", newline="", encoding="utf-8") as log_file:
            writer = csv.writer(log_file)
            writer.writerow(["timestamp", "pass", "exposure_us", "frame",
                             "filename", "mean", "max", "saturation_pct"])
            passes = []
            if not DARK_MODE:
                passes.append(("color", PIXEL_FORMAT_COLOR, "_color"))
            passes.append(("raw", PIXEL_FORMAT_RAW, ""))
            started = datetime.now()
            for pass_name, pixel_format, suffix in passes:
                capture_pass(camera, pass_name, pixel_format, suffix, writer,
                             frames_per_exposure)
                log_file.flush()
            elapsed = (datetime.now() - started).total_seconds()
        print("Finished in {:.0f} s. Data saved under {}".format(
            elapsed, IMAGES_ROOT))
        return 0
    except genicam.GenericException as exception:
        print("Camera error: {}".format(exception))
        return 1
    except RuntimeError as exception:
        print("Capture error: {}".format(exception))
        return 1
    except KeyboardInterrupt:
        print("Interrupted by user.")
        return 130
    finally:
        try:
            if camera.IsGrabbing():
                camera.StopGrabbing()
            camera.Close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
