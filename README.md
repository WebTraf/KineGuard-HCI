# KineGuard: Preventing Accidental Clicks ("Midas Touch") in Touchless 3D Gesture Interfaces

**Nitai Dasa Agrawal** · Human-Computer Interaction · Final term project · https://github.com/WebTraf/KineGuard-HCI

KineGuard recognises the five phases of a mid-air hand gesture (Rest, Preparation, Stroke, Hold,
Retraction) from 3D Kinect motion data. Only a confident, intentional Stroke acts as a click, so a
surgeon can navigate MRI scans without touching anything and without accidental clicks.

| Metric (1,975 held-out frames) | Published MLP baseline | KineGuard |
|---|---|---|
| Accuracy | 56.10% | **92.00%** |
| Macro-F1 | 49.78% | **91.00%** |
| ROC-AUC | 81.17% | **99.18%** |
| False clicks | 16.17% | **3.03%** (0.94% with safety gate τ = 0.55) |
| Time per frame (CPU) | | **0.079 ms** |

## Contents

| Folder | What it holds |
|---|---|
| [`Term_Paper/`](Term_Paper) | Final term paper (PDF) and the Overleaf LaTeX source (folder + `.zip` ready for *Overleaf → New Project → Upload Project*) |
| [`Presentation/`](Presentation) | Final presentation (`.pptx` and PDF) |
| [`Documentation/`](Documentation) | Full project documentation ([PDF](Documentation/KineGuard_Project_Documentation.pdf)): installation, usage, architecture, website guide, API, retraining, deployment |
| [`Execution_Video/`](Execution_Video) | `FinalCodeRunningDemo.mp4`: the final model running on the held-out test set |
| [`Code_and_Website/`](Code_and_Website) | All code, trained model, dataset, results, figures and the Flask website ([README](Code_and_Website/README.md)) |

## Quick start

```bash
cd Code_and_Website
pip install -r requirements.txt
python3 src/run_final_model.py      # reproduces the paper's results (~5 s)
./run_final_website.sh              # website at http://127.0.0.1:5050 ("Continue with demo account")
```

## Credits
- Dataset: UCI Gesture Phase Segmentation (Madeo, Wagner & Peres), https://doi.org/10.24432/C5Z32C
- Baseline: Madeo, Lima & Peres, ACM SAC 2013, https://doi.org/10.1145/2480362.2480373
- MRI: Colin 27 average brain, © 1993-2009 Louis Collins, McConnell Brain Imaging Centre, MNI, McGill University
  (notice in `Code_and_Website/data/mri/LICENSE.txt`)
