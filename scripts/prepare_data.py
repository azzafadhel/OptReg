"""Rebuild data/cof.csv.gz from the public Mercado et al. (2018) property table.

Steps follow Deshwal, Simon & Doppa (2021): drop one void-fraction outlier, turn element
counts into number densities, and min-max scale each feature over the whole library.

    python scripts/prepare_data.py path/to/properties.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from optreg.data import COF_FEATURES, DATA_DIR

OUTLIER_ROW = 48225  # void fraction > 1
ELEMENTS = ["carbon", "fluorine", "hydrogen", "nitrogen", "oxygen", "sulfur", "silicon"]
GEOMETRY = {
    "void_fraction": "void fraction [widom]",
    "density": "density [kg/m^3]",
    "largest_included_sphere_diameter": "largest included sphere diameter [A]",
    "largest_free_sphere_diameter": "largest free sphere diameter [A]",
    "surface_area": "surface area [m^2/g]",
}


def build_cof_table(properties: pd.DataFrame) -> pd.DataFrame:
    raw = properties.drop(index=OUTLIER_ROW).reset_index(drop=True)
    raw.columns = raw.columns.str.strip()
    table = pd.DataFrame({new: raw[old] for new, old in GEOMETRY.items()})
    for element in ELEMENTS:
        table[f"density_{element}"] = raw[f"num {element}"] / raw["supercell volume [A^3]"]
    table = table[COF_FEATURES]
    table = (table - table.min()) / (table.max() - table.min())
    table.insert(0, "name", raw["name"].str.strip())
    table["deliverable_capacity"] = raw["deliverable capacity [v STP/v]"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("properties", type=Path, help="properties.csv from Materials Cloud")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "cof.csv.gz")
    args = parser.parse_args()
    table = build_cof_table(pd.read_csv(args.properties))
    table.to_csv(args.out, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"wrote {len(table)} rows to {args.out}")


if __name__ == "__main__":
    main()
