"""QSAR pipeline: PD-L1 inhibitor pIC50 regression.

Featurises molecules with RDKit descriptors, Mordred 2D descriptors, MACCS keys
and Morgan fingerprints, then compares Random Forest, Gradient Boosting and
XGBoost across five feature sets. Finally it selects features with SHAP
computed on the TRAINING split only and re-scores on the held-out test split.

Usage:
    python src/run_qsar.py                 # full run
    python src/run_qsar.py --quick         # descriptors only, smaller models
Writes:
    results/metrics_feature_sets.csv, results/metrics_shap_selected.csv,
    results/shap_importance.csv, results/worst_predictions.csv,
    results/*.png, RESULTS.md
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from mordred import Calculator, descriptors
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

RDLogger.DisableLog("rdApp.*")

DATA_PATH = os.path.join("data", "qsar_clean.csv")
RESULTS_DIR = "results"
RANDOM_STATE = 42
TEST_SIZE = 0.2
TOP_N_FEATURES = 50


def build_models(quick: bool) -> dict:
    n_rf = 100 if quick else 500
    n_gbm = 100 if quick else 300
    n_xgb = 100 if quick else 500
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=n_rf, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting Machine": GradientBoostingRegressor(
            n_estimators=n_gbm, learning_rate=0.05, max_depth=3,
            random_state=RANDOM_STATE
        ),
        "XGBoost": XGBRegressor(
            n_estimators=n_xgb, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, objective="reg:squarederror",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def clean_features(X: pd.DataFrame) -> pd.DataFrame:
    """Drop non-numeric, constant, mostly-missing and duplicate columns."""
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=True) > 1]
    X = X.loc[:, X.isna().mean() < 0.2]
    X = X.fillna(X.median())
    X = X.loc[:, ~X.columns.duplicated()]
    return X.astype(float)


def featurise(df: pd.DataFrame, quick: bool) -> dict:
    mols = [Chem.MolFromSmiles(s) for s in df["Smiles"]]
    assert all(m is not None for m in mols), "unparseable SMILES in clean data"

    rdkit_df = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in mols])
    rdkit_df.columns = [f"RDKIT_{c}" for c in rdkit_df.columns]
    print(f"RDKit descriptors: {rdkit_df.shape}")

    maccs_df = pd.DataFrame(
        [list(MACCSkeys.GenMACCSKeys(m)) for m in mols],
        columns=[f"MACCS_{i}" for i in range(167)],
    )
    print(f"MACCS keys: {maccs_df.shape}")

    morgan_gen = GetMorganGenerator(radius=2, fpSize=1024)
    morgan_df = pd.DataFrame(
        [list(morgan_gen.GetFingerprint(m)) for m in mols],
        columns=[f"Morgan_{i}" for i in range(1024)],
    )
    print(f"Morgan fingerprints: {morgan_df.shape}")

    if quick:
        desc_parts = [rdkit_df]
    else:
        calc = Calculator(descriptors, ignore_3D=True)
        mordred_df = calc.pandas(mols, quiet=False)
        mordred_df = mordred_df.apply(pd.to_numeric, errors="coerce")
        mordred_df.columns = [f"MORDRED_{c}" for c in mordred_df.columns]
        print(f"Mordred descriptors: {mordred_df.shape}")
        desc_parts = [rdkit_df, mordred_df]

    feature_sets = {
        "Descriptors": pd.concat(desc_parts, axis=1),
        "MACCS": maccs_df,
        "Morgan": morgan_df,
        "MACCS + Morgan": pd.concat([maccs_df, morgan_df], axis=1),
        "All Features": pd.concat(desc_parts + [maccs_df, morgan_df], axis=1),
    }
    return {name: clean_features(X) for name, X in feature_sets.items()}


def score(y_true, pred) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
        "MAE": float(mean_absolute_error(y_true, pred)),
        "R2": float(r2_score(y_true, pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="skip Mordred descriptors and use smaller models")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    # One row per molecule is guaranteed by prepare_data.py, so a random split
    # cannot put the same molecule on both sides.
    assert df["Smiles"].is_unique, "duplicate molecules in clean data"
    y = df["pIC50"]
    print(f"Molecules: {len(df)}  pIC50 range: "
          f"{y.min():.2f}-{y.max():.2f}  mean {y.mean():.2f}")

    feature_sets = featurise(df, args.quick)
    models = build_models(args.quick)

    # --- 1. Compare models across feature sets ---------------------------
    rows = []
    for fs_name, X in feature_sets.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        for m_name, model in models.items():
            model.fit(X_train, y_train)
            rows.append({"Feature_Set": fs_name, "Model": m_name,
                         **score(y_test, model.predict(X_test))})
            print(f"{fs_name:>15} | {m_name:>25} | R2 "
                  f"{rows[-1]['R2']:.4f} RMSE {rows[-1]['RMSE']:.4f}")

    metrics = pd.DataFrame(rows).sort_values("R2", ascending=False)
    metrics.to_csv(os.path.join(RESULTS_DIR, "metrics_feature_sets.csv"),
                   index=False)

    best_row = metrics.iloc[0]
    best_fs, best_model_name = best_row["Feature_Set"], best_row["Model"]
    print(f"\nBest: {best_model_name} on {best_fs} (R2 {best_row['R2']:.4f})")

    # --- 2. SHAP on the TRAINING split only, then feature selection ------
    # Computing SHAP on the test split and then selecting features from it
    # leaks test information into the model, so the "after selection" scores
    # come out optimistic. Everything below uses the training split only.
    X = feature_sets[best_fs]
    X_train, X_test, y_train, y_test, smiles_train, smiles_test = \
        train_test_split(X, y, df["Smiles"], test_size=TEST_SIZE,
                         random_state=RANDOM_STATE)

    shap_model = build_models(args.quick)[best_model_name]
    shap_model.fit(X_train, y_train)
    baseline = score(y_test, shap_model.predict(X_test))

    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_train)
    importance = pd.DataFrame({
        "Feature": X_train.columns,
        "MeanAbsSHAP": np.abs(shap_values).mean(axis=0),
    }).sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)
    importance.to_csv(os.path.join(RESULTS_DIR, "shap_importance.csv"),
                      index=False)
    print("\nTop 10 SHAP features (training split):")
    print(importance.head(10).to_string(index=False))

    plt.figure()
    shap.summary_plot(shap_values, X_train, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_summary.png"), dpi=150)
    plt.close()

    top_features = importance.head(TOP_N_FEATURES)["Feature"].tolist()
    sel_rows = []
    for m_name, model in build_models(args.quick).items():
        model.fit(X_train[top_features], y_train)
        sel_rows.append({"Model": m_name,
                         **score(y_test, model.predict(X_test[top_features]))})
    selected = pd.DataFrame(sel_rows).sort_values("R2", ascending=False)
    selected.to_csv(os.path.join(RESULTS_DIR, "metrics_shap_selected.csv"),
                    index=False)
    print(f"\nAfter SHAP selection ({TOP_N_FEATURES} features):")
    print(selected.to_string(index=False))

    # --- 3. Error analysis on the best model -----------------------------
    pred = shap_model.predict(X_test)
    errors = pd.DataFrame({
        "Smiles": smiles_test.values,
        "Actual_pIC50": y_test.values,
        "Predicted_pIC50": pred,
    })
    errors["Residual"] = errors["Actual_pIC50"] - errors["Predicted_pIC50"]
    errors["Abs_Error"] = errors["Residual"].abs()
    errors.sort_values("Abs_Error", ascending=False).to_csv(
        os.path.join(RESULTS_DIR, "worst_predictions.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].scatter(errors["Actual_pIC50"], errors["Predicted_pIC50"],
                    alpha=0.6)
    lims = [min(errors["Actual_pIC50"].min(), errors["Predicted_pIC50"].min()),
            max(errors["Actual_pIC50"].max(), errors["Predicted_pIC50"].max())]
    axes[0].plot(lims, lims, "r--")
    axes[0].set(xlabel="Actual pIC50", ylabel="Predicted pIC50",
                title=f"Predicted vs actual ({best_model_name})")
    axes[1].scatter(errors["Predicted_pIC50"], errors["Residual"], alpha=0.6)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set(xlabel="Predicted pIC50", ylabel="Residual",
                title="Residuals")
    axes[2].hist(errors["Abs_Error"], bins=25, edgecolor="black")
    axes[2].set(xlabel="Absolute error", ylabel="Molecules",
                title="Absolute error distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "error_analysis.png"), dpi=150)
    plt.close()

    # --- 4. Write RESULTS.md ---------------------------------------------
    with open("RESULTS.md", "w") as fh:
        fh.write("# Results\n\n")
        fh.write("Produced by `python src/prepare_data.py` followed by "
                 "`python src/run_qsar.py`"
                 f"{' --quick' if args.quick else ''}.\n\n")
        fh.write(f"Dataset: {len(df)} unique PD-L1 inhibitors with exact "
                 "(`=`) IC50 measurements, rebuilt from the raw ChEMBL "
                 f"export. pIC50 {y.min():.2f}-{y.max():.2f}, "
                 f"mean {y.mean():.2f}.\n\n")
        fh.write("## Models across feature sets\n\n")
        fh.write(metrics.to_markdown(index=False, floatfmt=".4f") + "\n\n")
        fh.write(f"Best: **{best_model_name}** on **{best_fs}** "
                 f"(R2 {baseline['R2']:.4f}, RMSE {baseline['RMSE']:.4f}, "
                 f"MAE {baseline['MAE']:.4f}).\n\n")
        fh.write(f"## After SHAP feature selection (top {TOP_N_FEATURES})\n\n")
        fh.write("SHAP values are computed on the training split only, so "
                 "these scores are not inflated by test-set leakage.\n\n")
        fh.write(selected.to_markdown(index=False, floatfmt=".4f") + "\n\n")
        fh.write("## Top 20 SHAP features\n\n")
        fh.write(importance.head(20).to_markdown(index=False, floatfmt=".4f"))
        fh.write("\n")
    print("\nWrote RESULTS.md and results/")


if __name__ == "__main__":
    main()
