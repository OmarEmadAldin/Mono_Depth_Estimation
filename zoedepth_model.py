import cv2
import torch
import numpy as np
from PIL import Image
import pathlib

def _patch_zoedepth_strict():
    candidates = list(pathlib.Path.home().glob(
        ".cache/torch/hub/isl-org_ZoeDepth*/zoedepth/models/model_io.py"
    ))
    if not candidates:
        return  # hub cache not found yet — will be patched after first download
    for path in candidates:
        text = path.read_text()
        if "strict=False" not in text:
            patched = text.replace(
                "model.load_state_dict(state)",
                "model.load_state_dict(state, strict=False)"
            )
            path.write_text(patched)
            print(f"[ZoeDepth] Patched {path}")


_patch_zoedepth_strict()
class ZoeDepthModel:
    NAME = "ZoeDepth"
    COLOR = (24, 95, 165)   # BGR

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{self.NAME}] Using device: {self.device}")
        print(f"[{self.NAME}] Loading …")

        self.model = torch.hub.load(
            "isl-org/ZoeDepth",
            "ZoeD_NK",
            pretrained=True,
            trust_repo=True,
        )
        self.model = self.model.to(self.device)   
        self.model.eval()
        print(f"[{self.NAME}] Ready.")

    def predict(self, bgr_frame: np.ndarray) -> np.ndarray:
        rgb     = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        with torch.no_grad():
            depth = self.model.infer_pil(pil_img)

        depth_np = np.array(depth, dtype=np.float32)

        if depth_np.shape[:2] != bgr_frame.shape[:2]:
            depth_np = cv2.resize(
                depth_np,
                (bgr_frame.shape[1], bgr_frame.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        return depth_np

    @staticmethod
    def info() -> dict:
        return {
            "name":        "ZoeDepth",
            "backbone":    "BEiT-Large + metric bin decoder",
            "depth_type":  "Absolute metric (metres)",
            "scale_aware": True,
            "training":    "Mixed datasets + metric fine-tuning",
            "strengths":   "Best accuracy, real-world scale, zero-shot",
        }


if __name__ == "__main__":
    import sys, time

    src = sys.argv[1] if len(sys.argv) > 1 else "webcam"
    cap = cv2.VideoCapture(0 if src == "webcam" else src)

    model = ZoeDepthModel()
    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 480))

        t0 = time.perf_counter()
        depth = model.predict(frame)
        fps = 1 / (time.perf_counter() - t0)

        d_min, d_max = depth.min(), depth.max()
        d_norm = (depth - d_min) / (d_max - d_min + 1e-6)
        vis = cv2.applyColorMap(
            (d_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
        )
        cv2.putText(vis, f"ZoeDepth  {fps:.2f} fps",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, f"{d_min:.2f}m — {d_max:.2f}m",
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("ZoeDepth Metric Depth", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()