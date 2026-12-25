# Data

## `cof.csv.gz`

69,839 hypothetical covalent organic frameworks with simulated methane deliverable capacity
(65 to 5.8 bar, 298 K; v STP/v).

- **Source:** R. Mercado et al., *In Silico Design of 2D and 3D Covalent Organic Frameworks for
  Methane Storage Applications*, Chem. Mater. 30(15), 2018. Data:
  [Materials Cloud 2018.0003/v1](https://doi.org/10.24435/materialscloud:2018.0003/v1).
- **License:** CC BY 4.0.
- **Changes:** one outlier removed (void fraction above 1), element counts converted to number
  densities, each feature min-max scaled to [0, 1] over the whole library. The processing follows
  [Deshwal, Simon and Doppa (2021)](https://github.com/aryandeshwal/bo_of_cofs).

To rebuild it, download `properties.tgz` from the source above, extract it and run:

```bash
python scripts/prepare_data.py path/to/properties.csv
```

## `mof.csv` (not included)

98,694 metal-organic frameworks with usable gravimetric and volumetric hydrogen capacities. This
table is not redistributed here. Get it from its authors:

- **Source:** A. Ahmed and D. J. Siegel, *Predicting hydrogen storage in MOFs via machine
  learning*, Patterns 2(7), 2021,
  [doi:10.1016/j.patter.2021.100291](https://doi.org/10.1016/j.patter.2021.100291).
- **Download:** [HyMARC Data Hub](https://datahub.hymarc.org/dataset/computational-prediction-of-hydrogen-storage-capacities-in-mofs).

Save it as `data/mof.csv`, one row per MOF, with these column names:

| Column | Meaning |
|---|---|
| `D` | single-crystal density |
| `GSA`, `VSA` | gravimetric and volumetric surface area |
| `VF` | void fraction |
| `PV` | pore volume |
| `LCD`, `PLD` | largest cavity and pore limiting diameter |
| `UG` | usable gravimetric capacity (wt%) |
| `UV` | usable volumetric capacity (g/L) |

Then run `pytest`. It checks the row count and D(best) against the paper. Row order decides which
rows are held out and how ties are broken, so a different order can shift the results.
