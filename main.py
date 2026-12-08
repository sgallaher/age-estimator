#!/usr/bin/env python3
"""
age_estimator.py - Estimate age from a webcam photo or an image file.

Setup:
    pip install deepface tf-keras opencv-python

Usage:
    python age_estimator.py
    python age_estimator.py --camera 1 --output my_photo.jpg
    python age_estimator.py --input photo.jpg

Controls (in the preview window):
    SPACE   take the picture
    Q / ESC quit

The first run downloads the model weights (a few hundred MB), so it will be
slow once.
"""

import argparse
import sys
from pathlib import Path

import cv2

WINDOW_NAME = "Age Estimator"


def parse_args():
    parser = argparse.ArgumentParser(description="Estimate age from a photo or webcam.")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0). Try 1 if you have several cameras.")
    parser.add_argument("--input", type=Path,
                        help="Image file to analyze instead of opening a webcam.")
    parser.add_argument("--output", type=Path, default=Path("capture.jpg"),
                        help="Where to save the captured photo (default: capture.jpg).")
    parser.add_argument("--detector", default="opencv",
                        choices=["opencv", "ssd", "mtcnn", "retinaface", "mediapipe"],
                        help="Face detector backend (default: opencv). Some need extra packages.")
    return parser.parse_args()


def open_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index}. Check that it's connected, not in use "
                 "by another app, and that this terminal has camera permission.")
    return cap


def capture_photo(cap):
    """Show a live preview; return a frame when SPACE is pressed, or None on quit."""
    # Let the camera's auto-exposure settle
    for _ in range(10):
        cap.read()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read from the camera.")
            return None

        preview = frame.copy()
        cv2.putText(preview, "SPACE = capture   Q/ESC = quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, preview)

        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # SPACE
            return frame
        if key in (27, ord("q")):  # ESC or q
            return None


def estimate_age(frame, detector):
    """Run DeepFace age estimation. Returns a list of {age, region} results."""
    # Imported here so --help and camera errors show up instantly
    from deepface import DeepFace

    results = DeepFace.analyze(
        img_path=frame,  # BGR numpy array straight from OpenCV
        actions=["age"],
        detector_backend=detector,
        enforce_detection=True,
        silent=True,
    )
    return results if isinstance(results, list) else [results]


def annotate(frame, results):
    annotated = frame.copy()
    for face in results:
        r = face["region"]
        x, y, w, h = r["x"], r["y"], r["w"], r["h"]
        label = f"~{int(round(face['age']))} yrs"
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(annotated, label, (x, max(y - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    return annotated


def main():
    args = parse_args()

    if args.input:
        frame = cv2.imread(str(args.input))
        if frame is None:
            sys.exit(f"Could not read image {args.input}. Check that it exists and is a supported image.")
    else:
        cap = open_camera(args.camera)
        try:
            frame = capture_photo(cap)
        finally:
            cap.release()

    if frame is None:
        cv2.destroyAllWindows()
        print("No photo taken.")
        return

    cv2.imwrite(str(args.output), frame)
    print(f"Saved photo to {args.output}")
    print("Analyzing... (the first run downloads the model, so this may take a while)")

    try:
        results = estimate_age(frame, args.detector)
    except ValueError:
        if not args.input:
            cv2.destroyAllWindows()
        sys.exit("No face detected. Try better lighting and face the camera directly.")
    except Exception as exc:  # model download problems, missing packages, etc.
        if not args.input:
            cv2.destroyAllWindows()
        sys.exit(f"Age estimation failed: {exc}")

    for i, face in enumerate(results, start=1):
        print(f"Face {i}: estimated age is about {int(round(face['age']))} years")
    print("(Estimates are typically off by several years.)")

    annotated = annotate(frame, results)
    out_annotated = args.output.with_name(args.output.stem + "_annotated" + args.output.suffix)
    cv2.imwrite(str(out_annotated), annotated)
    print(f"Saved annotated photo to {out_annotated}")

    if not args.input:
        cv2.imshow(WINDOW_NAME, annotated)
        print("Press any key in the image window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()