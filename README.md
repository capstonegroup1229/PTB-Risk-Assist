# PTB Risk Assist: Explainable Machine Learning for Early Prediction of Preterm Birth from Maternal Multi-omics

Capstone Project (CPG 2026-275), Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala.
Mentor: Dr. Ashima Singh.

PTB Risk Assist predicts preterm birth from molecules measured in a pregnant woman's blood or urine, explains every prediction with SHAP, and packages the best model as an offline desktop application.

## Results

We re-ran each published method on exactly the same data splits as our own models, so every comparison is like-for-like.

| Dataset | Task | Published | Ours |
| --- | --- | --- | --- |
| Jehan et al. 2020 (81 women, 3 omics) | Preterm vs term, AUROC | 0.83 | **0.864** (95% CI 0.78–0.93) |
| Espinosa et al. 2023 (231 women, 3 omics) | Weeks from blood draw to delivery, Pearson r | 0.65 (MAE 3.0 wk) | **0.686** (MAE 2.74 wk) |
| Detroit, GEO GSE150167 (SomaLogic proteome) | Spontaneous preterm delivery at 27–33 weeks, AUROC | 0.76 | **0.784** (95% CI 0.74–0.82) |
| Pooled Jehan + Espinosa (302 women, 964 shared proteins) | Preterm vs term, AUROC | – | 0.648 (95% CI 0.584–0.706) |

Deep-learning models (GRU, LSTM) were also tested on every dataset and did not beat the tree ensembles. The full results, the 24 logged experiments and the limitations are in the report.

## Repository contents

```
PTB-Risk-Assist/
├── app/          Desktop application PTB Risk Assist (Python, PySide6) with the trained Detroit model
├── analysis/     Final analysis code for the four tracks (run on Kaggle)
├── data/         Jehan 2020 and Espinosa 2023 datasets and the pooled 302-woman table (Detroit data is in app/data)
├── test_data/    CSV files for testing and demonstrating the app
└── report/       Final capstone report (PDF) and its LaTeX source
```

| Folder | Details |
| --- | --- |
| [`app/`](app/) | Source code, trained model (`model/ptb_detroit_model.joblib`), screenshots and the automated smoke test. See [`app/README.md`](app/README.md). |
| [`analysis/`](analysis/) | `track1_jehan_multiomics_ptb.py`, `track2_espinosa_weeks_to_delivery.py`, `track3_detroit_proteomics_sptd.py`, `track4_pooled_302_women.py`. See [`analysis/README.md`](analysis/README.md). |
| [`data/`](data/) | `jehan2020/`, `espinosa2023/` and `combined_302_women_proteins.csv`. The Detroit data (GSE150167) is in `app/data/`. See [`data/README.md`](data/README.md). |
| [`test_data/`](test_data/) | Real held-out patients, synthetic and faulty files. See [`test_data/HOW_TO_TEST.md`](test_data/HOW_TO_TEST.md). |
| [`report/`](report/) | `PTB_Risk_Assist_Capstone_Report.pdf` and `latex/` (open `main.tex` in Overleaf, compile with pdfLaTeX). |

## Run the desktop application

Requires Python 3.12 or newer.

```bash
cd app
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py              # start the app
python main.py --selftest   # quick check: loads the model, scores a patient, opens the window
```

To build a double-clickable app on macOS, follow "make a real `.app`" in [`app/README.md`](app/README.md). On Windows, run this in `app/` with the environment active; the app appears in `dist\PTB Risk Assist\`:

```bash
pip install -r requirements-build.txt
pyinstaller --noconfirm --clean --windowed --name "PTB Risk Assist" --icon assets/icon.png --add-data "model;model" --add-data "assets;assets" --hidden-import sklearn.ensemble._forest --hidden-import sklearn.tree._classes main.py
```

The app needs 50 SomaLogic plasma protein values from a blood sample taken at 27–33 weeks. It shows whether the woman is at higher or lower risk of spontaneous preterm delivery, and which proteins drove the result. Try it with the built-in demo patients or with the files in `test_data/`.

![New assessment screen](app/docs/screenshots/1_assess_demo_sptd.png)

## Team

| Roll No. | Name |
| --- | --- |
| 102319115 | Tanish Thakur |
| 102303517 | Divyansh Kashyap |
| 102317124 | Akshat Singh Rawat |
| 102306143 | Samarveer Thakur |
| 102319056 | Archisha Kalia |

## Disclaimer

PTB Risk Assist is a research prototype built on public data. It is not a medical device and must not be used for clinical decisions.
