# MonoDepth2 Based on encoder decoder (like AutoEncoder not like transformer ) so it's faster than Midas on GPU and Cpu but Midas
# more popular and better in accuracy
import sys
sys.path.insert(0, "/home/omar_ben_emad/Mono_Depth_Estimation/monodepth2") # kan fe mo4kla waghtny da kan 7alha bs m4 shart twaghk
import os
import cv2
import torch
import numpy as np
from monodepth2.layers import disp_to_depth  # type: ignore
from monodepth2 import networks
from monodepth2.utils import download_model_if_doesnt_exist


class Monodepth2Model:
    NAME = "Monodepth2"
    COLOR = (15, 110, 86)
    MODEL_NAME = "mono_640x192"

    def __init__(self):
        
        self._check_import()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # 34an Cuda
        print(f"[{self.NAME}] Using device: {self.device}")

        # Optional performance boost
        torch.backends.cudnn.benchmark = True

        
        download_model_if_doesnt_exist(self.MODEL_NAME)
        model_dir = os.path.join("models", self.MODEL_NAME)
        encoder_path = os.path.join(model_dir, "encoder.pth")
        decoder_path = os.path.join(model_dir, "depth.pth")

        self.encoder = networks.ResnetEncoder(18, False)
        enc_dict = torch.load(
            encoder_path,
            map_location="cpu",
            weights_only=False
        )

        self.feed_height = enc_dict["height"]
        self.feed_width  = enc_dict["width"]

        filtered = {
            k: v for k, v in enc_dict.items()
            if k in self.encoder.state_dict()
        }

        self.encoder.load_state_dict(filtered)
        self.encoder = self.encoder.to(self.device)
        self.encoder.eval()
        self.decoder = networks.DepthDecoder(
            num_ch_enc=self.encoder.num_ch_enc, scales=range(4)
        )

        self.decoder.load_state_dict(
            torch.load(decoder_path, map_location="cpu", weights_only=True)
        )
        self.decoder = self.decoder.to(self.device)
        self.decoder.eval()

        print(f"[{self.NAME}] Ready  "
              f"(input size: {self.feed_width}×{self.feed_height}).")

    @staticmethod # M4 lazm t3mlha bs lf wra elcode b2a
    def _check_import():
        try:
            import monodepth2 
        except ImportError:
            raise ImportError(
                "\n[Monodepth2] Package not found.\n"
                "  git clone https://github.com/nianticlabs/monodepth2\n"
                "  export PYTHONPATH=\"$PYTHONPATH:$(pwd)/monodepth2\"\n"
            )

    def predict(self, bgr_frame: np.ndarray) -> np.ndarray:
        rgb     = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.feed_width, self.feed_height))

        inp = torch.from_numpy(resized).float() / 255.0
        inp = inp.permute(2, 0, 1).unsqueeze(0)

        inp = inp.to(self.device)

        with torch.no_grad():
            features = self.encoder(inp)
            outputs  = self.decoder(features)

        disp = outputs[("disp", 0)]
        _, depth = disp_to_depth(disp, min_depth=0.1, max_depth=100.0)

        depth_np = depth.squeeze().detach().cpu().numpy().astype(np.float32)

        return cv2.resize(
            depth_np,
            (bgr_frame.shape[1], bgr_frame.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )


if __name__ == "__main__":
    import time

    cap = cv2.VideoCapture(0)
    model = Monodepth2Model()
    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        t0 = time.perf_counter()
        depth = model.predict(frame)
        fps = 1 / (time.perf_counter() - t0)
        d = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)
        vis = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

        cv2.putText(vis, f"Monodepth2  {fps:.2f} fps",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Monodepth2 Depth", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()