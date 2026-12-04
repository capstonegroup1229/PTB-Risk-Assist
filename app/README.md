# PTB Risk Assist: desktop application

A native desktop application (macOS / Windows / Linux) that predicts **spontaneous preterm delivery (sPTD)** from **50 maternal plasma proteins** measured at **27–33 weeks** of pregnancy, and explains every prediction.

It uses the final capstone model: a scale-corrected Random Forest + Extra Trees ensemble on the Detroit cohort (GEO GSE150167). Benchmark AUROC is **0.784**, against **0.76** for the published winning method, with the same test protocol.

![New assessment](docs/screenshots/1_assess_demo_sptd.png)

## Features

| Screen | What it does |
| --- | --- |
| **New assessment** | Enter, load or import the 50 protein values; one-click **Assess risk** → risk level, model probability, risk gauge and a **SHAP chart** of the proteins that drove the result. Values outside the typical range are highlighted, invalid values are blocked, and a gestational-age warning appears outside 27–33 weeks. Demo patients (held out from training) can **reveal their actual outcome**. **Export a PDF report.** |
| **Patient history** | Every assessment is saved in a local **SQLite database**. Search, reopen, export PDF, export everything to CSV, delete. |
| **Batch screening** | Score a whole CSV (one woman per row, SomaLogic IDs or gene symbols as headers). Shows top-3 driver proteins per woman; export results; save all to history; open any row in detail. |
| **About the model** | Benchmark against the paper, how the model works, the most important proteins, and limitations. |

The app also has a menu bar with keyboard shortcuts (⌘N new, ⌘O import, ⌘B batch, ⌘P PDF, ⌘1–4 switch screens) and works fully offline.

## Architecture

```
                        ┌───────────────────────── PTB Risk Assist (PySide6 / Qt desktop app) ─────────────────────────┐
 user ── values/CSV ──► │  ui/assess_page   ui/history_page   ui/batch_page   ui/about_page      (ui/main_window, style) │
                        │        │                 │                 │                                                    │
                        │        ▼                 ▼                 ▼                                                    │
                        │  ptb/core.py  ── prepare(): match columns, fill missing, standardise                           │
                        │               ── score():   RF + ET probabilities → z-score each (training OOF mean/SD) → average │
                        │               ── explain(): exact TreeSHAP (ptb/tree_shap.py) → per-protein contributions        │
                        │  ptb/storage.py ── SQLite patient history        ptb/report.py ── PDF report (Qt)               │
                        │  ptb/charts.py  ── matplotlib charts (screens + PDF)                                           │
                        └──────────────────────────────── model/ptb_detroit_model.joblib ────────────────────────────────┘
                                      ▲ created by export_model.py from data/GSE150167_proteomics.csv
```

- **No `shap` package at runtime.** `ptb/tree_shap.py` is our own implementation of exact TreeSHAP (Lundberg et al. 2018). It matches `shap.TreeExplainer` to about 1e-16 and keeps the packaged app small and simple.
- **Model file** contains the two tree models, training statistics, the decision threshold and the protein list. It is built by `export_model.py`, which keeps **10 demo women out of training** for an honest live demo.

## Folder layout

```
app/
├── main.py                 # start the app  (python main.py · python main.py --selftest)
├── ptb/                    # application package
│   ├── core.py  tree_shap.py  storage.py  report.py  charts.py
│   └── ui/  main_window.py  assess_page.py  history_page.py  batch_page.py  about_page.py  widgets.py  style.py
├── model/                  # trained model + demo patients + input template
├── data/                   # Detroit proteomics data (only needed to retrain)
├── assets/icon.png         # app icon
├── export_model.py         # retrain / re-export the model
├── build_app.sh            # build the double-clickable app with PyInstaller
├── tests/smoke_test.py     # end-to-end test of every screen (20 checks)
├── docs/screenshots/       # screenshots for the report / slides + example_report.pdf
└── requirements.txt  requirements-build.txt
```

---

## Step-by-step: run it on your Mac

You already have the **`ptb`** conda environment (Python 3.13) from the Streamlit app. Reuse it.

**1. Open the folder in VS Code.** File → Open Folder → choose **`app`**, the folder that contains `main.py`. Open a terminal with Terminal → New Terminal.

**2. Activate the environment**
```bash
conda activate ptb
python --version          # should say 3.13.x
```
If you don't have it yet: `conda create -n ptb python=3.13 -y` and then `conda activate ptb`.

**3. Install the packages** (about 2 minutes; PySide6 is the new one)
```bash
pip install -r requirements.txt
```

**4. Self-test**: checks the model loads and the window opens; a window flashes briefly.
```bash
python main.py --selftest
```
Expected output:
```
Model OK: ... 10/10 demo patients classified correctly
Window OK: opened and assessed demo_15025 -> higher risk
PTB Risk Assist self-test passed
```
If it fails with a model or pickle error, rebuild the model for your package versions with `python export_model.py`, then run the self-test again.

**5. Run the app**
```bash
python main.py
```

**6. Try it**
1. **New assessment** → pick a demo patient → **Load demo patient** → **Assess risk** → **Reveal actual outcome**.
2. **Typical term** → Assess (lower risk). **Typical sPTD** → Assess (higher risk).
3. Edit a protein value, such as raising PDE11A. An amber cell means outside the typical range. Click Assess risk again.
4. **Export PDF report…**
5. **Batch screening** → **Load demo patients** → **Save all to history**.
6. **Patient history** → search `demo_` → double-click a row to reopen it.
7. **About the model**.

## Step-by-step: make a real `.app` you can double-click (about 5 minutes)

```bash
conda activate ptb
pip install -r requirements-build.txt
bash build_app.sh
```
The result is **`dist/PTB Risk Assist.app`**. Drag it into **Applications** or the Dock and open it like any Mac app.

- If macOS says it *"cannot be opened because Apple cannot check it"*: right-click the app → **Open** → **Open**. You only need to do this once; it happens because the app isn't signed with an Apple developer certificate.
- On Windows, run the same commands in **Git Bash**. The app is `dist\PTB Risk Assist\PTB Risk Assist.exe`.
- The app is about 300–400 MB because it bundles Python, Qt and scikit-learn.

## Where data is stored

Patient history is stored in a SQLite file. Its exact path is shown under **Help → About PTB Risk Assist**. On macOS it is in `~/Library/Application Support/PTBRiskAssist/`. To reset the history, delete that file.

## Run the automated test

```bash
QT_QPA_PLATFORM=offscreen python tests/smoke_test.py
```
It runs every screen's main actions (20 checks), writes screenshots and an example PDF to `tests/out/`, and ends with `20/20 checks passed`.

## Demo script for the panel (about 3 minutes)

1. **About the model** (20 s): "AUROC 0.784 vs 0.76 published, same protocol, 100 train/test splits."
2. **New assessment** (90 s): load a held-out sPTD patient → Assess → walk through banner, gauge and SHAP chart ("PDE11A, ITGA2B, GPT push risk up…") → Reveal outcome. Repeat with a control patient. Edit one protein to show the model reacting.
3. **Export PDF report** and open it (20 s).
4. **Batch screening** (30 s): Load demo patients → results with top drivers → Save all to history.
5. **Patient history** (20 s): search, reopen a record.
6. Close on the limitations: research prototype, one US cohort, not yet validated in Indian women.

**Backup:** record a screen video of this demo beforehand. Note that 10/10 on the demo patients is luck with only 10 women; quote the benchmark (accuracy 0.71, AUROC 0.784).

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: PySide6` | The environment isn't active or packages aren't installed → `conda activate ptb`, then `pip install -r requirements.txt` |
| Model fails to load / `InconsistentVersionWarning` | `python export_model.py`, then `python main.py --selftest` |
| `qt.qpa.plugin: Could not load the Qt platform plugin` | Reinstall: `pip install --force-reinstall PySide6==6.12.1` |
| "No protein columns found" on CSV import | Use SomaLogic IDs (SL016555) or gene symbols (PDE11A) as headers; Batch screening → **Save input template…** |
| App won't open after build ("unidentified developer") | Right-click → Open (see above) |

## Data and citation

Tarca AL et al., *Crowdsourcing assessment of maternal blood multi-omics for predicting gestational age and preterm birth*, Cell Reports Medicine 2021. Data: NCBI GEO **GSE150167** (SomaLogic, platform GPL28509). **Research prototype: not a medical device and not for clinical decisions.**
