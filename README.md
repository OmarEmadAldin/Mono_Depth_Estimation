# Mono Depth Estimation
### MiDaS v3.1 · Monodepth2 · ZoeDepth
This project provides a comparative pipeline for three state-of-the-art monocular depth estimation models:

MiDaS v3.1 (DPT-based Transformer)
Monodepth2 (CNN Encoder-Decoder)
ZoeDepth (Metric Depth Transformer)

It evaluates them on the same input stream (video/webcam) and generates:

Individual depth videos
A side-by-side comparison video
Runtime performance (FPS)

We can notice the only one not tranformer based is Monodepth2


## Run together

```bash
python main.py                                      # webcam
python main.py --source video.mp4                  # video file
python main.py --source video.mp4 --width 320 --max_frames 30   
python main.py --source video.mp4 --models midas zoedepth       # subset
```
it runs headless to make it faster


## Use in your own code

```python
from models import MiDaSModel, Monodepth2Model, ZoeDepthModel
import cv2

frame = cv2.imread("image.jpg")
depth = ZoeDepthModel().predict(frame)   # float32 H×W in metres
```

## Output files

| File | Content |
|------|---------|
| depth_output/comparison.mp4 | All 3 side-by-side |
| depth_output/MiDaS_v31_depth.mp4 | MiDaS only |
| depth_output/Monodepth2_depth.mp4 | Monodepth2 only |
| depth_output/ZoeDepth_depth.mp4 | ZoeDepth only |

## Models Overview
### MiDaS V3.1

It's Transformer-based as it used VIT 
Backbone: BEiT-Large
Depth Type: Relative depth (scale-ambiguous) as it gives you depth of object based on another one in the image so it tells which object is more far

### Monodepth2
It'sCNN-based Encoder-Decoder
Backbone: ResNet-18
Depth Type: Relative depth same as transformer but it's lower in accuracy than tranformer based 

### ZoeDepth
It's Tranformer Based too like Midas 
Backbone: BEiT-Large + bin-based decoder
Depth Type: Absolute (metric depth in meters) which is the best 

## Result

<p align="center">
  <img src="depth_output/output.gif" width="200%" />
</p>
