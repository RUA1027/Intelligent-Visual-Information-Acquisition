# Image-guided acquisition of a sparse linear light field

> **Development disclosure.** I published the source and results after the project. I did not upload them to GitHub during development. I used AI-assisted programming and manually checked the implementation, analyzed the bench results, corrected the acquisition workflow and verified its geometric assumptions.

A hand-cranked rail can move one camera through the viewpoints needed for a sparse light field. The difficulty is knowing where the camera actually stopped and whether that frame is usable. I built a controller that measures motion from each photograph and tells the operator where to turn next. The same accepted views then provide the depth map and a refocusable image.

This was the Group 5 final project for Intelligent Visual Information Acquisition at Zhejiang University. I led the optical setup, calibration, capture and reconstruction software, bench trials and analysis. Haitian Jiang and Qiyifeng Cheng worked primarily on the slides and oral presentation.

![Canon camera on the hand-cranked rail and the projector and reference board on the bench](report/figures/bench.jpg)

## Measuring the rail from the images

A Canon EOS R50 at 18 mm viewed both the object and a board with 20 mm squares. I calibrated the 6000 × 4000 RAW image geometry using 32 board views. The global reprojection RMS was 1.490 pixels. Two accepted endpoint photographs set the rail direction and its measured travel per turn. For each later photograph, projecting the estimated camera center onto that direction gives the signed position along the rail. This is a position estimate from images. The experiment had no independent rail encoder. [Calibration parameters](data/calibration/r50_intrinsics_raw.json) · [Pose estimation](code/lf_analysis.py)

A moved board can look like a rotated camera. The controller cross-checks the board pose against background features outside the board. On the umbrella trial one frame indicated 0.241° of rotation from the board but only 0.003° from the scene. That discrepancy triggered a new board reference while keeping earlier views in the same coordinate system. [Scene tracking](code/lf_scene.py)

## Choosing and checking the next view

The two endpoint images give a range of disparities over the selected object region. Dividing the spread between the 98th and 2nd percentiles by the measured baseline gives the change in disparity per millimeter of rail travel. With a one-pixel allowance, the box scouts implied a maximum spacing of 1.32 mm across a 41.42 mm baseline. As acquisition continues, the controller chooses among the widest gaps in the measured positions. Each new photograph must pass position, board visibility, sharpness and brightness checks before it can advance the plan.

![Signed rail-position error on the box trial, with the rejected frame and its retake marked](report/figures/correction.png)

On the box, frame 26 landed 0.400 mm beyond its target, outside the 0.300 mm tolerance. The interface asked for a quarter turn back. Frame 27 landed 0.098 mm on the other side of the target and passed. The estimated displacement between the frames was 0.498 mm, which illustrates the value of measuring again after a crank instruction.

## What the seven trials produced

Of 135 photographs logged during acquisition, 105 passed online checks. Six trials yielded depth maps. The first headphone trial was reprocessed after a board shift, so its export includes 32 images although only 16 passed online. ROI coverage is the fraction of the selected image rectangle that passes the exporter's depth-confidence checks. The rectangle may include background. [Trial definitions and complete measurements](report/SparseLightField_Report.tex)

| Scene and illumination | Accepted online / logged | Views used in export | ROI coverage |
| --- | ---: | ---: | ---: |
| Headphones, ambient | 16 / 33 | 32 | 74.26% |
| Umbrella, ambient | 17 / 17 | 17 | 78.34% |
| White camera-shaped object, ambient | 21 / 23 | 21 | 53.74% |
| White camera-shaped object, projected dots | 7 / 9 | 7 | 73.44% |
| Box, projected dots | 26 / 29 | 26 | 86.08% |
| Skull, projected dots | 17 / 17 | 17 | 74.90% |
| Reflective lid, uniform white light | 1 / 7 | No export | No estimate |

![Reference images and reliable depths on the same color scale for the six completed trials](report/figures/roi-atlas.jpg)

Gray areas have no accepted depth. On the box, coverage was 86.08% inside the selected rectangle but only 20.90% across the whole frame. On the skull, 6,256 of 8,352 ROI pixels passed. Its 17 accepted views met the relaxed stopping rule while all 16 gaps still exceeded the strict spacing limit. The initial grid called for 33 views. A dense scan of the same scene would be needed to establish how many views could be saved at equal reconstruction quality. [Skull detail](report/figures/skull.jpg) · [Gap sizes as views were acquired](report/figures/gap-history.png)

## Depth, refocus and a failed scout pair

The exporter rectifies the views into a common rail frame, shifts them for each candidate inverse depth, and looks for minimum intensity variance across aligned views. The final mask requires texture, support from more than 60% of views and an interior depth minimum with sufficient confidence. For refocusing, it averages the warped images at a chosen depth. On the box, setting the focus near 529 mm brings the lettering and projected dots into alignment. Moving the focus to the background brings the checkerboard into alignment instead. All six exports had lower median tile-wise sharpness than their single-view references under the report's gradient metric. [Depth and refocus exporter](code/lf_export.py)

![Identical box and background crops from a single view and two reconstructed focal planes](report/figures/focus-crops.jpg)

The reflective lid failed earlier in the pipeline. All seven photographs contained a detectable board. After the first scout, board brightness in every endpoint attempt changed by more than the allowed ±3%. The last three attempts also failed the baseline check. Without a second accepted endpoint the controller could neither plan the scan nor export depth. The result locates a failure during capture. It leaves the lid's reconstructability after a successful capture open.

![Interface after repeated endpoint rejection on the reflective lid, with the board still detected](report/figures/lid-screen.jpg)

## Run and inspect

From the repository root, install the dependencies and run the controller and geometry checks against the synthetic camera.

```bash
python -m pip install -r requirements.txt
cd final-project/code
python tests/test_core.py
```

Launch the capture interface with `python lf_capture_gui.py` from the same directory. A new camera or zoom setting needs its own [RAW calibration](code/calibrate_r50.py). Physical capture uses CR3 files and `rawpy`. The [configuration](code/lf_settings.json) includes rail pitch, pose tolerances and photometric thresholds.
