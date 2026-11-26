"""Build a modelling-ready dataset from the raw ChEMBL export.

The raw export (Data_qsar.csv) is semicolon-separated and holds one row per
assay measurement, including censored values ("<", ">") that have no usable
numeric potency. This script keeps only exact ("=") IC50 measurements in nM,
converts them to pIC50, and averages replicate measurements of the same
molecule so that no molecule can appear in both the train and test split.

Usage:
    python src/prepare_data.py
Writes:
    data/qsar_clean.csv  with columns ID, Smiles, pIC50, n_measurements
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RAW_PATH = "Data_qsar.csv"
OUT_PATH = os.path.join("data", "qsar_clean.csv")

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    raw = pd.read_csv(RAW_PATH, sep=";")
    print(f"Raw rows: {len(raw)}")

    df = raw[
        (raw["Standard Type"] == "IC50")
        & (raw["Standard Units"] == "nM")
        & (raw["Standard Relation"] == "'='")
        & raw["Smiles"].notna()
        & raw["Standard Value"].notna()
        & (raw["Standard Value"] > 0)
    ].copy()
    print(f"Exact (=) IC50 measurements in nM: {len(df)}")

    # pIC50 = -log10(IC50 in M) = 9 - log10(IC50 in nM)
    df["pIC50"] = 9.0 - np.log10(df["Standard Value"].astype(float))

    # Canonicalise SMILES so that the same molecule written two ways collapses
    # into one record, and drop anything RDKit cannot parse.
    def canonical(smiles: str):
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol) if mol is not None else None

    df["Smiles"] = df["Smiles"].apply(canonical)
    n_unparsed = df["Smiles"].isna().sum()
    df = df[df["Smiles"].notna()]
    print(f"Dropped unparseable SMILES: {n_unparsed}")

    grouped = (
        df.groupby("Smiles")["pIC50"]
        .agg(pIC50="mean", n_measurements="count")
        .reset_index()
        .sort_values("Smiles")
        .reset_index(drop=True)
    )
    grouped.insert(0, "ID", range(len(grouped)))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    grouped.to_csv(OUT_PATH, index=False)

    print(f"Unique molecules: {len(grouped)}")
    print(grouped["pIC50"].describe())
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
