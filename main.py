import argparse
import os
import sys
import time
from typing import Optional, List, Dict
import cv2
import numpy as np

from midas_model import MiDaSModel
from monodepth2_model import Monodepth2Model
from zoedepth_model import ZoeDepthModel

COLORMAP = cv2.COLORMAP_INFERNO


def depth_to_colormap(depth: np.ndarray) -> np.ndarray:
    d = depth.astype(np.float32)
    lo, hi = d.min(), d.max()
    if hi - lo > 1e-6:
        d = (d - lo) / (hi - lo)
    else:
        d = np.zeros_like(d)
    return cv2.applyColorMap((d * 255).astype(np.uint8), COLORMAP)


def stamp(frame: np.ndarray, line1: str, line2: Optional[str] = None) -> np.ndarray:
    out = frame.copy()
    cv2.putText(out, line1, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, line1, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 1, cv2.LINE_AA)
    if line2:
        cv2.putText(out, line2, (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1, cv2.LINE_AA)
    return out


def make_writer(path: str, fps: float, w: int, h: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, (w, h))

def load_models(only: Optional[List[str]] = None) -> List:
    candidates = [MiDaSModel, Monodepth2Model, ZoeDepthModel]

    if only:
        candidates = [c for c in candidates
                      if c.NAME.lower().replace(" ", "") in
                      [n.lower().replace(" ", "") for n in only]]

    loaded = []
    for Cls in candidates:
        try:
            loaded.append(Cls())
        except Exception as exc:
            print(f"[WARN] Skipping {Cls.NAME}: {exc}\n")
    return loaded


def run(args):
    models = load_models(only=args.models)
    if not models:
        print("[ERROR] No models loaded. Aborting.")
        sys.exit(1)

    is_webcam = args.source.lower() == "webcam"
    cap = cv2.VideoCapture(0 if is_webcam else args.source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        sys.exit(1)

    src_fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0

    print(f"[INFO] {src_total} frames  |  {src_fps:.1f} fps")

    # Probe frame size from first frame
    ret, sample = cap.read()
    if not ret:
        print("[ERROR] Cannot read from source.")
        sys.exit(1)

    h0, w0  = sample.shape[:2]
    scale   = args.width / w0
    proc_w  = args.width
    proc_h  = int(h0 * scale) & ~1      # even height for mp4

    n      = len(models)
    comp_w = proc_w * (n + 1)
    comp_h = proc_h

    os.makedirs(args.output_dir, exist_ok=True)
    writers: Dict[str, cv2.VideoWriter] = {}
    writers["__comparison__"] = make_writer(
        os.path.join(args.output_dir, "comparison.mp4"),
        src_fps, comp_w, comp_h,
    )
    for m in models:
        tag = m.NAME.replace(" ", "_").replace(".", "")
        writers[m.NAME] = make_writer(
            os.path.join(args.output_dir, f"{tag}_depth.mp4"),
            src_fps, proc_w, proc_h,
        )

    fps_log: Dict[str, List[float]] = {m.NAME: [] for m in models}

    # Rewind — reuse the already-read sample frame first
    frame_idx = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("[INFO] Processing frames — no display (headless mode).")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if args.max_frames and frame_idx >= args.max_frames:
            break

        frame  = cv2.resize(frame, (proc_w, proc_h))
        panels = [stamp(frame, "Original")]

        for m in models:
            t0    = time.perf_counter()
            depth = m.predict(frame)
            fps_v = 1.0 / max(time.perf_counter() - t0, 1e-6)
            fps_log[m.NAME].append(fps_v)

            color_depth = depth_to_colormap(depth)

            if "Zoe" in m.NAME:
                line2 = f"{depth.min():.2f} m — {depth.max():.2f} m"
            else:
                line2 = f"{fps_v:.2f} fps"

            annotated = stamp(color_depth, m.NAME, line2)
            writers[m.NAME].write(annotated)
            panels.append(annotated)

        composite = np.concatenate(panels, axis=1)
        writers["__comparison__"].write(composite)

        frame_idx += 1

        # Progress every 10 frames
        if frame_idx % 10 == 0:
            row = "  |  ".join(
                f"{m.NAME}: {np.mean(fps_log[m.NAME][-10:]):.2f} fps"
                for m in models
            )
            pct = (f"{frame_idx}/{src_total} "
                   f"({frame_idx/src_total*100:.1f}%)" if src_total
                   else f"{frame_idx} frames")
            print(f"  [{pct}]  {row}")

    # Tear-down
    cap.release()
    for w in writers.values():
        w.release()

    print(f"  Frames processed : {frame_idx}")
    for m in models:
        if fps_log[m.NAME]:
            avg = np.mean(fps_log[m.NAME])
            print(f"  {m.NAME:<18}  "
                  f"avg {1/avg*1000:6.0f} ms/frame   ({avg:.2f} fps)")

    out_abs = os.path.abspath(args.output_dir)
    print(f"\n  Saved to: {out_abs}/")
    print(f"    • comparison.mp4")
    for m in models:
        tag = m.NAME.replace(" ", "_").replace(".", "")
        print(f"    • {tag}_depth.mp4")
    print("─" * 56)


def parse_args():
    p = argparse.ArgumentParser(
        description="Compare MiDaS v3.1, Monodepth2, and ZoeDepth on video."
    )
    p.add_argument("--source", default="webcam")
    p.add_argument("--output_dir", default="depth_output")
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--models", nargs="+", default=None, metavar="MODEL")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())