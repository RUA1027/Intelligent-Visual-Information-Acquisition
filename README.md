# Intelligent Visual Information Acquisition

> **Development disclosure.** I published this coursework collection after the labs and final project. I did not upload the code and results to GitHub during the work. I used AI-assisted programming and was responsible for manual code checks, acquisition and workflow corrections, and analysis of the imaging geometry and results.

This Zhejiang University course collection follows an imaging pipeline from sensor characterization to 3D reconstruction. The [labs](labs/README.md) cover camera response and noise, camera calibration and augmented reality, passive stereo, and active stereo with structured illumination. The [final project](final-project/README.md) uses image feedback to guide a camera on a hand-cranked rail and reconstruct a sparse linear light field. Across seven bench trials, six produced a depth export. The most informative failure stopped at the photometric acceptance stage, while the board pose was still available.

![Depth and confidence from the projected-texture skull trial](final-project/report/figures/skull.jpg)

Install the core dependencies with `python -m pip install -r requirements.txt`. The final project's synthetic camera and controller tests run without capture hardware:

```bash
cd final-project/code
python tests/test_core.py
```
