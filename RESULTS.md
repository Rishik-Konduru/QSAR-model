# Results

Produced by `python src/prepare_data.py` followed by `python src/run_qsar.py`.

Dataset: 738 unique PD-L1 inhibitors with exact (`=`) IC50 measurements, rebuilt from the raw ChEMBL export. pIC50 4.03-9.68, mean 6.31.

## Models across feature sets

| Feature_Set    | Model                     |   RMSE |    MAE |     R2 |
|:---------------|:--------------------------|-------:|-------:|-------:|
| Descriptors    | Random Forest             | 0.6394 | 0.4742 | 0.2978 |
| MACCS + Morgan | XGBoost                   | 0.6404 | 0.4383 | 0.2955 |
| Descriptors    | XGBoost                   | 0.6593 | 0.4664 | 0.2533 |
| Descriptors    | Gradient Boosting Machine | 0.6632 | 0.4864 | 0.2444 |
| Morgan         | XGBoost                   | 0.6681 | 0.4606 | 0.2333 |
| MACCS          | Random Forest             | 0.6718 | 0.4938 | 0.2248 |
| MACCS          | XGBoost                   | 0.6723 | 0.4930 | 0.2235 |
| MACCS + Morgan | Gradient Boosting Machine | 0.6747 | 0.4942 | 0.2182 |
| MACCS          | Gradient Boosting Machine | 0.6796 | 0.5103 | 0.2066 |
| All Features   | XGBoost                   | 0.6817 | 0.4688 | 0.2018 |
| Morgan         | Gradient Boosting Machine | 0.6992 | 0.5053 | 0.1603 |
| MACCS + Morgan | Random Forest             | 0.7106 | 0.4765 | 0.1327 |
| All Features   | Gradient Boosting Machine | 0.7121 | 0.5115 | 0.1289 |
| All Features   | Random Forest             | 0.7230 | 0.5008 | 0.1020 |
| Morgan         | Random Forest             | 0.7435 | 0.4874 | 0.0504 |

Best: **Random Forest** on **Descriptors** (R2 0.2978, RMSE 0.6394, MAE 0.4742).

## After SHAP feature selection (top 50)

SHAP values are computed on the training split only, so these scores are not inflated by test-set leakage.

| Model                     |   RMSE |    MAE |     R2 |
|:--------------------------|-------:|-------:|-------:|
| Gradient Boosting Machine | 0.6404 | 0.4623 | 0.2956 |
| Random Forest             | 0.6481 | 0.4769 | 0.2784 |
| XGBoost                   | 0.6531 | 0.4681 | 0.2673 |

## Top 20 SHAP features

| Feature             |   MeanAbsSHAP |
|:--------------------|--------------:|
| MORDRED_SpMax_A     |        0.3306 |
| MORDRED_SpDiam_A    |        0.1424 |
| MORDRED_TpiPC10     |        0.0399 |
| MORDRED_AXp-7d      |        0.0358 |
| MORDRED_AMID_N      |        0.0243 |
| MORDRED_piPC10      |        0.0200 |
| MORDRED_SssO        |        0.0196 |
| MORDRED_piPC6       |        0.0167 |
| MORDRED_piPC9       |        0.0145 |
| MORDRED_MID_N       |        0.0110 |
| MORDRED_piPC7       |        0.0101 |
| MORDRED_IC1         |        0.0080 |
| MORDRED_GATS6p      |        0.0080 |
| RDKIT_BCUT2D_LOGPHI |        0.0077 |
| RDKIT_VSA_EState10  |        0.0071 |
| MORDRED_piPC5       |        0.0069 |
| MORDRED_ETA_eta_F   |        0.0069 |
| RDKIT_VSA_EState1   |        0.0064 |
| MORDRED_AATSC6se    |        0.0062 |
| MORDRED_VSA_EState3 |        0.0061 |
