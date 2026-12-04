# Test data for PTB Risk Assist

Seven CSV files, each testing one part of the app. Values are log2 SomaLogic protein levels for the 50 proteins the model uses.

- **File 1:** real women from the Detroit study who were **held out of training**.
- **Files 2–4, 6, 7:** **synthetic**. They were made by moving between the typical term and typical preterm profiles and adding random noise. They are not real patients.

Columns the app doesn't use (`expected_result`, `true_outcome`, `profile`, `hospital`…) are simply ignored. They are there so you can check the app's answers.

| File | Where to load it | What should happen |
| --- | --- | --- |
| `1_demo_patients_real_heldout.csv` | **Batch screening → Import CSV…** | 10 rows: 5 higher risk, 5 lower risk. Every result matches `expected_result`, and also the real `true_outcome` (10/10; lucky with 10 women, real accuracy is about 0.71). |
| `2_synthetic_patients.csv` | **Batch screening → Import CSV…** | 12 rows: 7 higher, 5 lower. As `profile` goes from −0.5 (very term-like) to +1.5 (very preterm-like), the probability rises from about 5% to 99%. SYN-03 (54%) and SYN-10 (51%) are **borderline**, just under the threshold. |
| `3_gene_symbol_headers.csv` | **Batch screening → Import CSV…** | Columns are named by gene (PDE11A, GPT…) instead of SomaLogic ID; the app still matches them. 4 rows: SYN-01 to 03 lower, SYN-04 higher (same as in file 2). |
| `4_missing_and_extra_columns.csv` | **Batch screening → Import CSV…** | 5 proteins missing in every row, and the text "not measured" in one cell of SYN-03. The app warns that missing values were filled with the cohort median, ignores the extra `hospital` / `maternal_age` columns, and still scores all 5 rows (2 higher, 3 lower). The **Missing filled** column shows 5, or 6 for SYN-03. |
| `5_bad_file_no_proteins.csv` | **Batch screening → Import CSV…** | Error message *"None of the 50 protein columns were found"*. No crash. |
| `6_single_patient.csv` | **New assessment → Import CSV…** | Fills patient ID **SYN-07** and gestational age **30.1 weeks**. Assess risk → **HIGHER RISK, about 97%**. |
| `7_out_of_range_values.csv` | **New assessment → Import CSV…** | 4 protein cells turn **amber** (outside the typical range). Assess risk → **LOWER RISK, about 39%**. |

## Extra things to try

1. After loading file 2: **Save all to history** → open **Patient history** → search `SYN` → double-click a row to reopen it.
2. Open SYN-09 in **New assessment** (select the row → *Open selected in assessment*). Raise **PDE11A** by 1 and click **Assess risk**: the risk goes up. Lower **AGER**: the risk also goes up, because higher AGER is protective in this model.
3. Set the gestational age to 35 weeks: an orange warning appears, because the model is only valid for 27–33 weeks.
4. **Export PDF report…** for any patient and open the PDF.
5. **Batch screening → Export results CSV…** and open it in Excel.
