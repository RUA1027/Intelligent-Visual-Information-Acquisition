# Imaging labs

> **Development disclosure.** I published the lab code and results after completing the coursework. The code was developed with AI-assisted programming. I manually checked the code, verified the experimental workflow and interpreted the camera and reconstruction results. In Lab 3 I wrote the code and comments by hand and consulted DeepSeek and the OpenCV manual for programming and conceptual guidance.

These four imaging labs follow the measurements a 3D pipeline depends on. The first characterizes the camera's response to light. The next uses a board of known dimensions to relate image pixels to the scene. The last two recover depth from a stereo pair, first with the object's own texture and then with texture supplied by a projector.

## Lab 1. Camera response and noise

I compared the Basler camera's 12-bit raw Bayer values with its processed RGB8 output during an exposure sweep at 0 dB gain. The analysis converts the stored raw values back to native digital numbers (DN) before fitting response or estimating noise. Repeated frames at each setting allow temporal variation at a pixel to be measured separately from brightness differences across the target. The separate gain sweep records clipping alongside the usable pixel count. [Analysis code](lab01/Code/analyze_lab1.py) · [Exposure measurements](lab01/Analysis/summary.csv) · [Gain measurements](lab01/Analysis/gain_summary.csv)

![Measured raw and processed camera response as exposure increases](lab01/Analysis/figures/response_compare.png)

From 3.2 to 6.4 ms, the raw midtone mean rose from 111.37 to 222.80 DN. Over the same interval the processed green-channel mean rose from 47.44 to 67.97 on its 8-bit scale. By 100 ms, 46.11% of raw pixels in the reported saturation statistic had clipped. The exposure response therefore needs both its encoding and operating range to be interpretable. The [raw photon-transfer curve](lab01/Analysis/figures/raw_ptc.png) relates temporal variance to signal level over that sweep.

## Lab 3. Camera calibration and augmented reality

A board with 7 × 7 inner corners and 17 mm squares supplies points at known positions in a plane. Detecting those corners across views yields intrinsics and lens distortion. For a new photograph, the pose solver estimates the board-to-camera transform. The demo projects three axes and a wireframe cube through the calibrated camera so their positions can be checked against the actual board. [Calibration script](lab03/calibration.py) · [Saved parameters](lab03/calibration_data.npz) · [Live-camera version](lab03/ar_realtime.py)

![Axes and a projected wireframe cube on the supplied physical checkerboard photograph](lab03/samples/ar-overlay.jpg)

To reproduce the overlay using the included photograph, run this command from the repository root.

```bash
python labs/lab03/ar_demo.py --output ar-overlay.png
```

## Lab 4. Passive stereo and colored point clouds

Stereo calibration supplies the relative camera poses. Rectification then puts corresponding points on approximately the same row, leaving a horizontal disparity to estimate. The depth pipeline compares semi-global block matching (SGBM) windows of 3, 7, 11, 15 and 21 pixels on the color wheel and skull. Increasing the window gathers more texture, but a window that crosses a depth boundary combines evidence from two surfaces. The saved comparison reports both disparity-derived depth and how many pixels return a valid match. [Calibration and disparity code](lab04/code/calib_depth.py) · [Window-size statistics](lab04/report_figures/Fig6_blocksize_chart.png)

![Depth recovered from the stereo pair at five different matching-window sizes](lab04/report_figures/Fig3_depth_vs_blocksize.png)

The color point-cloud step has a separate calibration problem. The two cameras record different values for the same patch on the color wheel. The script fits an affine color transform on matched samples, rejects high-residual pairs and refits before assigning colors to the reconstructed points. For the additional skull poses, the matcher estimates the center of its disparity range from the image pair because the object position changed. [Color fitting](lab04/code/color_pointcloud.py) · [Corrected colors](lab04/report_figures/Fig4_colour_correction.png) · [Clouds and camera poses](lab04/report_figures/Fig5_pointclouds_with_cameras.png)

## Lab 5. Projected texture and structured light

On a stationary skull, I compared a single stereo pair under coarse projected speckle with a sequence of complementary Gray-code patterns and four phase shifts. Speckle provides local texture for SGBM. The sequence gives pixels a projector coordinate that can be matched between cameras, but requires the scene to remain still across the exposures. A row alignment estimated on the speckle pair reduced median vertical residual among the retained feature matches from 33.31 to 0.38 pixels. [Reconstruction code](lab05/code/depth_cloud.py) · [Row-alignment check](lab05/report/figures/epipolar.png)

| Skull sequence | Speckle stereo | Gray code and phase |
| --- | ---: | ---: |
| Accepted pixels in the full 2592 × 1944 image | 1,946,096 | 817,268 |
| Full-image depth coverage | 38.62% | 16.22% |
| Median accepted depth | 1,797.31 mm | 1,791.09 mm |

![Aligned skull crops with both numerical depth maps plotted on the same scale](lab05/report/figures/common_scale_crop.png)

The common scale makes the holes in the structured-light map visible against the more extensive speckle reconstruction. On the 813,059 pixels accepted by both methods, the median absolute difference was 5.56 mm. Both reconstructions share calibration and much of that overlap lies on the rear surface. Measuring absolute error would require an independent depth reference. [Point-cloud views](lab05/report/figures/pointclouds.png) · [Acquisition sequence and numerical report](lab05/report/Lab5_report.tex)

Install dependencies from the repository root with `python -m pip install -r requirements.txt`. The Lab 3 static example includes its input image. Live Basler capture requires `pypylon` and the camera driver. Reprocessing the exposure, stereo and projected-pattern experiments requires the corresponding acquisition sequences.
