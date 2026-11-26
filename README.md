# QSAR-model

An ML pipeline predicting PD-L1 inhibitor potency (pIC50) from molecular structure.
Features come from RDKit descriptors, Mordred 2D descriptors, MACCS keys and Morgan
fingerprints; Random Forest, Gradient Boosting and XGBoost are compared across five
feature sets, then SHAP is used for feature selection and interpretation.

Data source: ChEMBL assay records for PD-L1 (Programmed cell death 1 ligand 1),
exported to `Data_qsar.csv`.

## Results

Best model: **Random Forest on RDKit + Mordred descriptors, R² 0.298** (RMSE 0.639,
MAE 0.474) on a held-out 20% test split of 738 molecules. Full tables are in
[RESULTS.md](RESULTS.md).

## Running it

```bash
pip install -r requirements.txt
python src/prepare_data.py      # Data_qsar.csv -> data/qsar_clean.csv
python src/run_qsar.py          # add --quick to skip the Mordred descriptors
```

`run_qsar.py` writes `RESULTS.md` and `results/` (metrics, SHAP importances, worst
predictions, plots). The full run takes a few minutes on a laptop; `--quick` takes
under a minute. `CODE.ipynb` walks through the same steps.

## Layout

| Path | What it is |
| --- | --- |
| `Data_qsar.csv` | Raw ChEMBL export, semicolon-separated, 1,770 assay rows |
| `src/prepare_data.py` | Builds the modelling dataset from the raw export |
| `src/run_qsar.py` | Featurisation, model comparison, SHAP selection, error analysis |
| `CODE.ipynb` | Notebook walkthrough |
| `RESULTS.md`, `results/` | Output of the last run |

## How the dataset is built

The raw export holds one row per assay measurement and is not ready for modelling:

- Of 1,770 rows, only 968 are exact (`=`) IC50 measurements. 795 are censored (`<`),
  5 are `>`, and a censored value gives no usable numeric potency.
- The same molecule appears in several rows, so a naive split can put one molecule in
  both train and test.

`prepare_data.py` keeps the exact measurements in nM, converts them with
pIC50 = 9 − log10(IC50 nM), canonicalises the SMILES with RDKit, and averages
replicates. That leaves **738 unique molecules**, pIC50 4.03 to 9.68, mean 6.31.

## Note on the earlier numbers

An earlier version of this README reported R² 0.69 from 1,770 records. Those numbers
came from a cleaned CSV that was never committed, with a pIC50 range of 6.70 to 10.29
that the raw ChEMBL export does not support — most likely censored (`<`) values treated
as exact measurements, which compresses the potency range and makes the task look
easier than it is. The numbers above are from the rebuilt dataset and are reproducible
from what is in this repository.

The earlier notebook also selected features using SHAP values computed on the **test**
split and then scored on that same split, which leaks test information into the model.
SHAP selection now runs on the training split only.
