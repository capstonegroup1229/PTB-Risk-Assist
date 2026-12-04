# Analysis code

Final code for the four tracks of the project. Each script is the code of the Kaggle notebook that produced the results in the report, saved as a Python file.

| Script | Track | Data | Result |
| --- | --- | --- | --- |
| `track1_jehan_multiomics_ptb.py` | 1: preterm vs term from cell-free RNA, urine metabolome and plasma proteome | Jehan et al. 2020 (81 women) | AUROC 0.864 (published 0.83) |
| `track2_espinosa_weeks_to_delivery.py` | 2: weeks from blood draw to delivery from proteome, metabolome and lipidome | Espinosa et al. 2023 (231 women) | Pearson r 0.686, MAE 2.74 weeks (published 0.65, 3.0) |
| `track3_detroit_proteomics_sptd.py` | 3: spontaneous preterm delivery from SomaLogic proteins (the model used in the app) | Detroit cohort, GEO GSE150167 | AUROC 0.784 at 27–33 weeks (published 0.76) |
| `track4_pooled_302_women.py` | 4: preterm vs term on the pooled Jehan + Espinosa protein table | `../data/combined_302_women_proteins.csv` | AUROC 0.648 |

## Input files

Each script looks for its input files under `/kaggle/input/` (on Kaggle) or in the folder given by the `DATA_DIR` environment variable.

| Script | Files it reads |
| --- | --- |
| Track 1 | `metadata.csv`, `Proteomics.csv`, `Metabolomics.csv`, `Transcriptomics.csv` (in `../data/jehan2020/`) |
| Track 2 | `multiomics_feature_key.csv`, `feature_table.csv`, `clinical_targets.csv`, `feature_correlations.csv` (in `../data/espinosa2023/`) |
| Track 3 | `GSE150167_proteomics.csv`, `GPL28509_annotation.csv` (in `../data/detroit_gse150167/`) |
| Track 4 | `combined_302_women_proteins.csv` (included in `../data/`) |

All input data are in this repository.

## Running

The scripts were run as Kaggle notebooks with 4 CPU cores. They install `xgboost`, `torch` and `shap` automatically if these are missing. Results tables and figures are written to `/kaggle/working`, or to the current folder when run elsewhere.

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn xgboost torch shap joblib
DATA_DIR=../data/jehan2020     python track1_jehan_multiomics_ptb.py
DATA_DIR=../data/espinosa2023  python track2_espinosa_weeks_to_delivery.py
DATA_DIR=../data/detroit_gse150167 python track3_detroit_proteomics_sptd.py
cd ../data && python ../analysis/track4_pooled_302_women.py   # finds the CSV in the current folder
```
