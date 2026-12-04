# Data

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
