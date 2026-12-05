# Imaging labs

> **Development disclosure.** I published the lab code and results after completing the coursework. The code was developed with AI-assisted programming. I manually checked the code, verified the experimental workflow and interpreted the camera and reconstruction results. In Lab 3 I wrote the code and comments by hand and consulted DeepSeek and the OpenCV manual for programming and conceptual guidance.

| Lab | Implemented workflow | Saved evidence |
| --- | --- | --- |
| [1 · Camera response and noise](lab01) | Basler acquisition with exposure and gain sweeps, raw and color response, photon-transfer analysis and a noise-model comparison | [Exposure response](lab01/Analysis/figures/response_compare.png), [gain summary](lab01/Analysis/gain_summary.csv) |
| [3 · Calibration and augmented reality](lab03) | Chessboard intrinsics, pose estimation and projection of a virtual object into static and live camera views | [Calibration parameter archive](lab03/calibration_data.npz) |
| [4 · Passive stereo](lab04) | Stereo calibration and rectification, block-size sweeps, SGBM disparity, color correction and colored 3D point clouds | [Depth versus block size](lab04/report_figures/Fig3_depth_vs_blocksize.png), [point-cloud views](lab04/report_figures/Fig5_pointclouds_with_cameras.png) |
| [5 · Active stereo](lab05) | Single-pair speckle matching compared with Gray-code and four-step phase-shift decoding | [Depth maps](lab05/report/figures/saved_depths.png), [report](lab05/report/Lab5_report.tex) |

The Lab 5 skull sequence illustrates why geometric diagnostics belong upstream of the reconstruction. On the retained feature matches, an additional row alignment reduced median vertical residual from **33.31 px to 0.38 px**. On 813,059 pixels where both methods returned depth, the median absolute difference was **5.56 mm**. That number measures agreement between methods sharing the same calibration. Gray-code decoding retained a smaller image region than speckle matching.

The Python scripts in each lab document their expected acquisition inputs. Live Basler acquisition also requires `pypylon` and the camera driver.

The Lab 3 static example can run without a live camera. From this repository's root, run `python labs/lab03/ar_demo.py --output ar-overlay.png` to render the axes and cube on the supplied checkerboard image. The [saved overlay](lab03/samples/ar-overlay.jpg) shows the resulting projection.
