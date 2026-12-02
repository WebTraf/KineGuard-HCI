# KineGuard: Preventing Accidental Clicks ("Midas Touch") in Touchless 3D Gesture Interfaces

**Author:** Nitai Dasa Agrawal (24MCCE02) · Human-Computer Interaction term project

KineGuard recognises the five phases of a mid-air hand gesture (Rest, Preparation, Stroke, Hold,
Retraction) from 3D Kinect motion data, so that only an intentional stroke acts as a click when a
surgeon navigates MRI scans without touching anything. Data: UCI Gesture Phase Segmentation
dataset (9,873 frames at 30 Hz).

Results (term paper, 1,975 held-out frames): accuracy 56.10% → 92.00%, Macro-F1 49.78% → 91.00%,
ROC-AUC 99.18%, false clicks 16.17% → 3.03% (0.94% with the safety gate at τ = 0.55), 0.079 ms per frame.

## Website
`./run_final_website.sh` → http://127.0.0.1:5050 (log in with "Continue with demo account").

- **Landing page:** five-phase gesture model, pipeline (32 → 42 → 207 features → 4-model ensemble →
  safety gate), headline results, HCI principles, paper abstract, contributions and PDF.
- **Results page** (`/results`, public): model comparison, interactive τ trade-off, confusion matrices,
  per-phase F1, feature-group importance, the stricter contiguous-episode test, all paper figures.
- **Workspace** (`/studio`, login): final model vs. the published baseline on the class demo, surgical MRI
  and Midas Touch sessions or any uploaded CSV; MRI viewer (real whole-head T1 scan, 128 slices in three views, that
  sweeps through the head with each swipe, zooms where the hand points during Hold, and has a Cine mode), hand-movement view, live safety-gate
  slider (τ), Midas Touch rescue count, session event log, and What-if sliders for shaping a stroke.

## Folder layout
| Folder / file | Contents |
|---|---|
| `paper/` | Final term paper (PDF + LaTeX source) |
| `website/` | Final website (Flask) |
| `src/` | Feature engineering, training/evaluation and figure generation |
| `models/kinefusion_bundle.joblib` | Final model and the published MLP baseline |
| `data/` | UCI dataset, demo sessions, and `data/mri/` Colin 27 whole-head T1 MRI (with its copyright notice) |
| `results/`, `figures/` | Benchmark metrics and paper figures |
| `sample_sessions/` | Sample CSV sessions to upload in the workspace |
| `class_demo/` | Class demo CSV |
| `deploy/` | Publish the website to Vercel (see `deploy/DEPLOY.md`) |

## Run locally
```bash
pip install -r requirements.txt
./run_final_website.sh          # http://127.0.0.1:5050
```

## Run the final model (read-only, ~5 s)
```bash
python3 src/run_final_model.py          # live results on the 1,975 held-out frames
python3 src/run_final_model.py --tau 0.7   # try another safety-gate threshold
```

## Retrain (overwrites models/ and results/)
```bash
python3 src/train_and_evaluate.py   # final model + results/benchmark_metrics.json
python3 src/generate_figures.py     # figures/
python3 src/build_mri_atlas.py      # MRI viewer images (website/static/img/mri/) from data/mri/
cd paper && pdflatex Term_Paper_Final_24MCCE02_Nitai_Dasa_Agrawal.tex   # rebuild the paper
```

## Credits
- Dataset: UCI Gesture Phase Segmentation (Madeo, Wagner & Peres), https://doi.org/10.24432/C5Z32C
- Baseline: Madeo, Lima & Peres, ACM SAC 2013, https://doi.org/10.1145/2480362.2480373
- MRI: Colin 27 average brain (T1, whole head), © 1993-2009 Louis Collins, McConnell Brain Imaging Centre, MNI,
  McGill University (https://nist.mni.mcgill.ca/colin-27-average-brain/); Holmes et al., J. Comput. Assist.
  Tomogr. 22(2):324-333, 1998 (https://doi.org/10.1097/00004728-199803000-00032); file from the FieldTrip GitHub
  repository (https://github.com/fieldtrip/fieldtrip/blob/master/template/anatomy/single_subj_T1_1mm.nii).
