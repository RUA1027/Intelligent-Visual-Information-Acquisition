"""Project axes and a wireframe cube onto a calibrated 7-by-7 checkerboard."""

import argparse
from pathlib import Path

import cv2
import numpy as np


BOARD = (7, 7)
SQUARE_MM = 17.0
DEFAULT_DIR = Path(__file__).resolve().parent


def render_overlay(image, intrinsics, distortion):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detected, corners = cv2.findChessboardCorners(gray, BOARD)
    if not detected:
        raise ValueError("Expected a visible checkerboard with 7 x 7 inner corners.")
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    board_points = np.zeros((BOARD[0] * BOARD[1], 3), dtype=np.float32)
    board_points[:, :2] = np.mgrid[:BOARD[0], :BOARD[1]].T.reshape(-1, 2) * SQUARE_MM
    solved, rotation, translation = cv2.solvePnP(board_points, corners, intrinsics, distortion)
    if not solved:
        raise ValueError("Could not estimate a board pose from the detected corners.")

    axes = np.vstack((np.zeros((1, 3)), 50.0 * np.eye(3))).astype(np.float32)
    face = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=np.float32)
    cube = np.vstack((face, face + (0, 0, 1))) * SQUARE_MM
    projected, _ = cv2.projectPoints(np.vstack((axes, cube)).astype(np.float32),
                                     rotation, translation, intrinsics, distortion)
    pixels = np.rint(projected.reshape(-1, 2)).astype(np.int32)

    output = image.copy()
    for endpoint, color in zip(pixels[1:4], ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.line(output, tuple(pixels[0]), tuple(endpoint), color, 6, cv2.LINE_AA)
    lower, upper = pixels[4:8], pixels[8:12]
    cv2.polylines(output, [lower], True, (0, 255, 0), 4, cv2.LINE_AA)
    cv2.polylines(output, [upper], True, (0, 0, 255), 4, cv2.LINE_AA)
    for start, end in zip(lower, upper):
        cv2.line(output, tuple(start), tuple(end), (255, 0, 0), 4, cv2.LINE_AA)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, default=DEFAULT_DIR / "samples/board.jpg")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_DIR / "calibration_data.npz")
    parser.add_argument("--output", type=Path, default=Path("ar-overlay.png"))
    args = parser.parse_args()

    try:
        image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode {args.image}.")
        with np.load(args.calibration, allow_pickle=False) as calibration:
            overlay = render_overlay(image, calibration["intrinsic_matrix"], calibration["distortion"])
        ok, encoded = cv2.imencode(args.output.suffix, overlay)
        if not ok:
            raise ValueError(f"Could not encode {args.output}.")
        encoded.tofile(args.output)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
