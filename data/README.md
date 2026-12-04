# Data

All three source datasets used in the project are included, plus the pooled table built from two of them.

| Folder / file | Dataset | Contents | Used by |
| --- | --- | --- | --- |
| `jehan2020/` | Jehan et al. 2020, 81 women (39 preterm, 42 term), 5 sites | `metadata.csv` (cohort, delivery and sampling week, site), `Proteomics.csv` (1,006 proteins), `Metabolomics.csv` (6,630 urine metabolites), `Transcriptomics.csv` (60,715 cell-free RNA genes) | `analysis/track1_jehan_multiomics_ptb.py` |
| `espinosa2023/` | Espinosa et al. 2023, 231 women, 5 sites | `feature_table.csv` (proteome, metabolome, lipidome), `multiomics_feature_key.csv` (feature names and omic layer), `clinical_targets.csv` (weeks from sampling to birth), `feature_correlations.csv` (authors' univariate correlations) | `analysis/track2_espinosa_weeks_to_delivery.py` |
| `../app/data/` | Detroit cohort, GEO GSE150167, 105 women x 2 blood draws | `GSE150167_proteomics.csv` (1,125 SomaLogic proteins), `GPL28509_annotation.csv` (protein ID to gene) | `analysis/track3_detroit_proteomics_sptd.py`, the desktop app |
| `combined_302_women_proteins.csv` | Pooled Jehan + Espinosa | see below | `analysis/track4_pooled_302_women.py` |

## Pooled table

`combined_302_women_proteins.csv` is the pooled protein table used in Track 4: 302 women from Jehan et al. 2020 (81) and Espinosa et al. 2023 (221), with the 964 plasma proteins measured in both studies.

| Columns | Meaning |
| --- | --- |
| `woman_id` | Sample identifier from the source study |
| `study` | `Jehan2020_NALab` or `Espinosa2023_Dryad` |
| `country_site` | Collection site |
| `preterm_birth` | 1 = preterm (before 37 weeks), 0 = term |
| `week_of_blood_sample`, `week_of_delivery` | Gestational weeks at sampling and at delivery |
| remaining 964 columns | Protein levels |

The Detroit proteomics data used by the desktop app (GEO accession [GSE150167](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150167)) is in `../app/data/`.

All data come from public, de-identified studies. Credit belongs to the original authors (see the report's references).
