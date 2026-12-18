# Titan 300 calibration from camera images

[Microscopy Hackathon 3, challenge 2.4](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L3) · **L3**

The solver estimates 52 hidden microscope parameters and reports an uncertainty for each. On three practice seeds (75, 779 and 706), it used **424–426 images per run** and averaged **99.49/100** on the official scorer. The score weights parameter accuracy at 60% and uncertainty intervals at 40%. Scores on hidden seeds may differ.

## Try the desktop demo on Windows 11 x64

1. [Download the ZIP](https://github.com/MagNetiCLLLL/Hackathon3-Submission/archive/refs/heads/main.zip), extract it to a writable folder and double-click **start_GUI.cmd** in the project root, next to `solver.py`. Allow 1.5 GB for setup. The first launch downloads Python, the GUI dependencies and the official simulator. Later launches work offline.
2. Choose **L3**, enter a practice seed such as **75** and click **Load**. Change a lens setting in **Free Control** to see its effect on the simulated image.
3. Keep **Standalone** and **Cap 3000**, then click **Find & match L3**. **Load** takes one extra reference image. The three solver runs took 15–22 minutes each.

## Run the standalone solver

For official evaluation, use the [fixed L3 submission](https://github.com/MagNetiCLLLL/Hackathon3-Submission/tree/01e8f0f28eb78eed4e9c0cdcfa42d518395faf75) with `solve.py` and `requirements.txt` at the root. The commands below use the current repository layout.

Use Python 3.12 with the official [MLM3 and EDMORE setup](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L3#setting-up). For practice, start a fresh server in a separate terminal.

```sh
python -m mlm3.column_oracle.server --level L3 --seed 75 --port 8790 --budget 3000 --time-limit 5400
```

From the repository root, run the standalone solver with the same seed.

```sh
python -m pip install -r setup/requirements.txt
python solver.py --level L3 --seed 75 --url http://127.0.0.1:8790 --out L3_75.json --team "Titan calibration"
```

## What improves the fit

- Approach each lens setting from both directions to separate gain from hysteresis.
- Use 128 unbinned, all-off images to measure the C2 aperture position and update nine correlated illumination parameters.
- Use gold diffraction to set the projection scale. Fit a model trained on simulated columns, then collect up to 32 extra images where uncertainty is highest.
