import cv2
import torch
import numpy as np
import time
import os


class MiDaSModel:
    NAME = "MiDaS v3.1"
    COLOR = (83, 74, 183)

    def __init__(self):
        print(f"[{self.NAME}] Loading...")
        MIDAS_PATH = "/home/omar_ben_emad/Mono_Depth_Estimation/MiDaS"

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        torch.backends.cudnn.benchmark = True

        # Load model
        self.model = torch.hub.load(
            MIDAS_PATH,
            "DPT_BEiT_L_512",
            source="local",
            pretrained=False)

        checkpoint_path = os.path.expanduser(
            "~/.cache/torch/hub/checkpoints/dpt_beit_large_512.pt")

        state_dict = torch.load(checkpoint_path,map_location=self.device,weights_only=True)
        self.model.load_state_dict(state_dict, strict=False)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Load transforms
        transforms = torch.hub.load(MIDAS_PATH,"transforms",source="local")
        self.transform = transforms.beit512_transform # The transform changes with respect to which version used or which weights

        print(f"[{self.NAME}] Ready.")

    def predict(self, bgr_frame: np.ndarray) -> np.ndarray:
        
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        # Transform → tensor
        inp = self.transform(rgb)
        inp = inp.to(self.device)

        with torch.no_grad():
            pred = self.model(inp)

        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=bgr_frame.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        return pred.detach().cpu().numpy().astype(np.float32)



def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open camera.")
        return

    model = MiDaSModel()
    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        start = time.perf_counter()
        depth = model.predict(frame)
        fps = 1.0 / (time.perf_counter() - start)

        depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)

        depth_vis = cv2.applyColorMap(
            (depth_norm * 255).astype(np.uint8),cv2.COLORMAP_INFERNO)

        cv2.putText(depth_vis,f"MiDaS v3.1 | {fps:.2f} FPS",
            (10, 30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255, 255, 255),2,cv2.LINE_AA,)
        cv2.imshow("MiDaS Depth", depth_vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()