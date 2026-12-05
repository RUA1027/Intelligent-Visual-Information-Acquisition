# Intelligent Visual Information Acquisition

> **Development disclosure.** I published this coursework collection after the labs and final project. I did not upload the code and results to GitHub during the work. I used AI-assisted programming and was responsible for manual code checks, acquisition and workflow corrections, and analysis of the imaging geometry and results.

This Zhejiang University course collection spans camera characterization, stereo depth and an image-guided light-field rig. In the final project, one Canon EOS R50 on a hand-cranked rail captured a static scene from several positions. I used each new image to check the camera's motion and decide which viewpoint to acquire next. Six of seven bench trials yielded a depth map. [Final project and results](final-project/README.md) · [Four imaging labs](labs/README.md)

![Camera, projector and checkerboard reference on the sparse light-field bench](final-project/report/figures/bench.jpg)

## The final project on the bench

I led the Group 5 technical work from calibration and control software through capture, reconstruction and analysis. Haitian Jiang and Qiyifeng Cheng contributed primarily to the presentation. The operator turned the crank and released the shutter. The controller estimated camera position from a chessboard, checked it against background features and measured the gaps between accepted viewpoints. The exporter used those measured positions to refocus the images and recover depth.

On the box trial, a photograph landed 0.400 mm past the target. The program requested a quarter turn back, and the next photograph was within 0.098 mm by the image-based position estimate. That scan returned confident depths for 86.08% of the selected region. On the skull, 17 views yielded 74.90% coverage. The gray regions in the figure show where the measurement lacked support. Both percentages use the selected object rectangle as their denominator. [Pose and planning code](final-project/code/lf_analysis.py) · [Correction trace](final-project/report/figures/correction.png)

![Depth and confidence mask on the skull under projected texture](final-project/report/figures/skull.jpg)

The reflective-lid trial stopped before reconstruction. Its chessboard stayed detectable, but six attempts to establish the second endpoint failed the brightness check. Across all seven trials 105 of 135 logged photographs passed online. The final project page gives the accepted and exported counts separately, including a headphone scan reprocessed after a board shift. [Trial-by-trial results and refocus examples](final-project/README.md)

## The imaging labs

| Lab | Question | Experiment and result |
| --- | --- | --- |
| 1. Camera response | When does a pixel value track exposure? | Paired raw Bayer and RGB measurements show the effect of in-camera processing and clipping. [Response curves](labs/lab01/Analysis/figures/response_compare.png) |
| 3. Calibration and AR | Does the estimated camera geometry place a known object correctly? | A physical checkerboard anchors a virtual cube whose projection can be reproduced from the included photograph. [Overlay](labs/lab03/samples/ar-overlay.jpg) |
| 4. Passive stereo | How does matching-window size affect the recovered surface? | Five SGBM window sizes on the same scenes expose the trade-off between support and detail. [Depth comparison](labs/lab04/report_figures/Fig3_depth_vs_blocksize.png) |
| 5. Active stereo | What changes when a projector supplies the correspondence cues? | Speckle stereo returned depth on 38.62% of the full image, compared with 16.22% for Gray code and phase on the stationary scene. [Common-scale comparison](labs/lab05/report/figures/common_scale_crop.png) |

![Same region of the skull reconstructed by two-camera speckle stereo and by Gray-code and phase decoding in Lab 5](labs/lab05/report/figures/common_scale_crop.png)

Lab 5 uses a stationary pair of cameras to match a projected pattern. The final project instead moves a single camera between viewpoints and uses its estimated positions in reconstruction. The two skull experiments therefore test different acquisition geometries.

## Try the geometry without capture hardware

From the repository root, these commands render the Lab 3 overlay from a real photograph and run the final project's synthetic camera and capture-controller checks.

```bash
python -m pip install -r requirements.txt
python labs/lab03/ar_demo.py --output ar-overlay.png
cd final-project/code
python tests/test_core.py
```

For a physical capture, the [final project guide](final-project/README.md) gives the GUI entry point and RAW calibration requirements. The [lab guide](labs/README.md) links each dataset summary, reconstruction script and experiment figure.
