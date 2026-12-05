# Image-guided acquisition of a sparse linear light field

> **Development disclosure.** I published the source and results after the project. I did not upload them to GitHub during development. I used AI-assisted programming and manually checked the implementation, analyzed the bench results, corrected the acquisition workflow and verified its geometric assumptions.

A rail can produce a linear light field with one camera, but screw turns alone give limited information about the actual position, image quality and spacing between usable views. The capture controller estimates pose from a calibrated chessboard, cross-checks it against background features, screens each exposure and chooses the next viewpoint by inspecting the remaining sampling gaps. Accepted views feed a plane-sweep depth and refocus exporter.

I led the Group 5 technical work, including the setup, calibration, capture and reconstruction software, and the bench experiments. Haitian Jiang and Qiyifeng Cheng contributed primarily to the presentation.

| Bench observation | Saved result |
| --- | --- |
| Seven trials | 135 logged photos, 105 accepted online, six depth exports |
| Box with projected texture | A 0.400 mm estimated overshoot triggered a correction. The next pose estimate was within 0.098 mm of target. Final reliable-depth coverage was 86.08% of the region of interest. |
| Skull under fixed speckle | 17/17 logged views accepted, 74.90% reliable-depth coverage in the selected region. The 33-view figure was the initial plan. |
| Reflective lid under uniform white illumination | The first scout was accepted. Six endpoint attempts failed the brightness gate despite valid board poses, so the run stopped before reconstruction. |

The reported position residual uses image-based pose, and the reported coverage uses the exporter’s confidence mask. The trials did not establish independent depth accuracy or matched-quality savings from adaptive sampling.

![Skull depth crop with missing estimates marked in gray](report/figures/skull.jpg)

`code/lf_capture_gui.py` is the capture interface. Pose validation and planning are in `lf_analysis.py`, with scene tracking in `lf_scene.py` and reconstruction exports in `lf_export.py`. Launch the GUI from `code/` with `python lf_capture_gui.py`. A new physical setup requires its own RAW calibration from `calibrate_r50.py`; CR3 decoding uses `rawpy`. The synthetic test suite exercises the geometry and capture logic without a physical camera. See the [technical report](report/SparseLightField_Report.tex) for trial settings, repeated rejection behavior and the limits of the measurements.
