"""Sinh 5 notebook trong thu muc `notebooks/` dua tren cac buoc cua pipeline.

Cach dung:
    python build_notebooks.py

Moi notebook chia phan pipeline thanh 1 cum logic, dung lai chinh artifact da
sinh boi `run_pipeline_instagram.py` (cache/, outputs/, saved_models/).
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def make_nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    for kind, src in cells:
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(src))
        elif kind == "code":
            nb.cells.append(nbf.v4.new_code_cell(src))
        else:
            raise ValueError(f"Loai cell khong ho tro: {kind}")
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}
    return nb


COMMON_IMPORTS = """
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

warnings.filterwarnings('ignore')
plt.style.use('dark_background')
sns.set_context('notebook', font_scale=1.05)

ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
DATA_PATH = ROOT / 'datashet' / 'instagram.csv'
CACHE_DIR = ROOT / 'cache'
OUT_DIR   = ROOT / 'outputs'
MODEL_DIR = ROOT / 'saved_models'

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
""".strip()


# ----------------------------------------------------------------------
# Notebook 1 — EDA
# ----------------------------------------------------------------------
NB1 = [
    ("md", "# 01 — EDA: Instagram Fake Account\n"
           "Notebook nay bao phu **Buoc 1 → 4** cua pipeline: load data,\n"
           "kiem tra missing, EDA va PCA + clustering."),
    ("code", COMMON_IMPORTS),
    ("md", "## Buoc 1 — Load data + chuan hoa ten cot"),
    ("code", """
df = pd.read_csv(DATA_PATH)
df.columns = (df.columns
              .str.strip()
              .str.replace(' ', '_')
              .str.replace('/', '_')
              .str.replace('#', 'num_')
              .str.replace('==', '_eq_'))
RENAME = {
    'profile_pic': 'profile_pic',
    'nums_length_username': 'digit_ratio_username',
    'fullname_words': 'fullname_words',
    'nums_length_fullname': 'digit_ratio_fullname',
    'name_eq_username': 'name_eq_username',
    'description_length': 'description_length',
    'external_URL': 'external_url',
    'private': 'private',
    'num_posts': 'num_posts',
    'num_followers': 'num_followers',
    'num_follows': 'num_follows',
    'fake': 'fake',
}
df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})
LABEL = 'fake'
print('Shape:', df.shape)
df.head()
""".strip()),
    ("code", "df.info()\ndf.describe().T"),
    ("md", "## Buoc 2 — Class distribution + Missing values"),
    ("code", """
counts = df[LABEL].value_counts().sort_index()
print(counts)
print('Missing:', df.isnull().sum().sum())
from IPython.display import Image, display
for name in ['01_label_distribution.png', '02_missing_values.png']:
    p = OUT_DIR / name
    if p.exists(): display(Image(filename=str(p)))
""".strip()),
    ("md", "## Buoc 3 — EDA: Histogram / Boxplot / Correlation"),
    ("code", """
from IPython.display import Image, display
for name in ['03_histograms.png', '04_boxplots.png', '05_correlation.png']:
    p = OUT_DIR / name
    if p.exists(): display(Image(filename=str(p)))
""".strip()),
    ("code", "corr = df.corr()\ncorr['fake'].drop('fake').sort_values()"),
    ("md", "## Buoc 4 — PCA + Clustering"),
    ("code", """
from IPython.display import Image, display
for name in ['06_pca_scatter.png', '07_clustering.png']:
    p = OUT_DIR / name
    if p.exists(): display(Image(filename=str(p)))
""".strip()),
]


# ----------------------------------------------------------------------
# Notebook 2 — Preprocessing
# ----------------------------------------------------------------------
NB2 = [
    ("md", "# 02 — Preprocessing\n"
           "Notebook nay bao phu **Buoc 5 → 8**: feature engineering (log1p),\n"
           "train/test split, IQR capping, imputer + scaler."),
    ("code", COMMON_IMPORTS),
    ("md", "## Buoc 5 — log1p cho count features"),
    ("code", """
df = pd.read_csv(DATA_PATH)
df.columns = (df.columns.str.strip().str.replace(' ', '_').str.replace('/', '_')
              .str.replace('#', 'num_').str.replace('==', '_eq_'))
df = df.rename(columns={'nums_length_username':'digit_ratio_username',
                        'nums_length_fullname':'digit_ratio_fullname',
                        'external_URL':'external_url'})
LABEL = 'fake'
COUNT_COLS = ['num_posts', 'num_followers', 'num_follows']
for col in COUNT_COLS:
    df[f'log1p_{col}'] = np.log1p(df[col])
feature_list = joblib.load(CACHE_DIR / 'feature_list.pkl')
print('Final features:', feature_list)
df[feature_list].head()
""".strip()),
    ("md", "## Buoc 6 — Stratified split 80/20"),
    ("code", """
y_train = np.load(CACHE_DIR / 'y_train.npy')
y_test  = np.load(CACHE_DIR / 'y_test.npy')
print('Train:', y_train.shape, 'Balance:', np.bincount(y_train))
print('Test :', y_test.shape,  'Balance:', np.bincount(y_test))
""".strip()),
    ("md", "## Buoc 7-8 — Outlier capping + StandardScaler"),
    ("code", """
X_train_scaled = np.load(CACHE_DIR / 'X_train_scaled.npy')
X_test_scaled  = np.load(CACHE_DIR / 'X_test_scaled.npy')
print('X_train_scaled:', X_train_scaled.shape, 'NaN:', int(np.isnan(X_train_scaled).sum()))
print('X_test_scaled :', X_test_scaled.shape,  'NaN:', int(np.isnan(X_test_scaled).sum()))
""".strip()),
    ("code", """
from IPython.display import Image, display
for name in ['08_before_after_scaling.png', '09_train_test_split.png']:
    p = OUT_DIR / name
    if p.exists(): display(Image(filename=str(p)))
""".strip()),
]


# ----------------------------------------------------------------------
# Notebook 3 — Training
# ----------------------------------------------------------------------
NB3 = [
    ("md", "# 03 — Training 6 models from scratch\n"
           "Notebook nay bao phu **Buoc 9 → 12**: khoi tao, train, predict\n"
           "6 mo hinh, sau do tao bang so sanh metrics."),
    ("code", COMMON_IMPORTS),
    ("code", """
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from models import (
    LogisticRegressionScratch, DecisionTreeScratch, RandomForestScratch,
    SVMScratch, KNNScratch, GaussianNBScratch,
)
X_train_scaled = np.load(CACHE_DIR / 'X_train_scaled.npy')
X_test_scaled  = np.load(CACHE_DIR / 'X_test_scaled.npy')
y_train = np.load(CACHE_DIR / 'y_train.npy')
y_test  = np.load(CACHE_DIR / 'y_test.npy')
""".strip()),
    ("code", """
all_models = {
    'Logistic Regression': LogisticRegressionScratch(lr=0.05, n_iter=1000),
    'KNN':                 KNNScratch(k=5),
    'Naive Bayes':         GaussianNBScratch(),
    'Decision Tree':       DecisionTreeScratch(max_depth=10, random_state=42),
    'Random Forest':       RandomForestScratch(n_estimators=60, max_depth=10, random_state=42),
    'SVM':                 SVMScratch(lr=0.001, lambda_param=0.01, n_iter=1000),
}
results = {}
for name, model in all_models.items():
    t0 = time.time(); model.fit(X_train_scaled, y_train); fit_t = time.time() - t0
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    results[name] = {'model': model, 'pred': y_pred, 'proba': y_proba, 'fit_time': fit_t}
    print(f'{name:22s} acc={accuracy_score(y_test, y_pred):.4f}  fit={fit_t:.2f}s')
""".strip()),
    ("code", """
rows = []
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['proba'])
    rows.append({
        'Model': name,
        'Accuracy':  accuracy_score(y_test, res['pred']),
        'Precision': precision_score(y_test, res['pred'], zero_division=0),
        'Recall':    recall_score(y_test, res['pred'], zero_division=0),
        'F1-Score':  f1_score(y_test, res['pred'], zero_division=0),
        'AUC':       auc(fpr, tpr),
        'FitTime_s': res['fit_time'],
    })
pd.DataFrame(rows).sort_values('F1-Score', ascending=False).round(4)
""".strip()),
]


# ----------------------------------------------------------------------
# Notebook 4 — Evaluation
# ----------------------------------------------------------------------
NB4 = [
    ("md", "# 04 — Evaluation\n"
           "Notebook nay bao phu **Buoc 13 → 16**: dashboard, classification\n"
           "report, confusion matrix top 3, ROC, PR curve va feature importance."),
    ("code", COMMON_IMPORTS),
    ("code", """
from IPython.display import Image, display
for name in ['10_dashboard.png',
             '11_confusion_top3.png',
             '12_roc.png',
             '13_pr_curve.png',
             '14_feature_importance.png']:
    p = OUT_DIR / name
    if p.exists(): display(Image(filename=str(p)))
""".strip()),
    ("md", "## Bang so sanh chi tiet"),
    ("code", "pd.read_csv(CACHE_DIR / 'comparison.csv')"),
    ("md", "## Classification report cua best model"),
    ("code", """
from sklearn.metrics import classification_report
results = joblib.load(CACHE_DIR / 'results.pkl')
comparison = pd.read_csv(CACHE_DIR / 'comparison.csv')
best_name = comparison.iloc[0]['Model']
y_test = np.load(CACHE_DIR / 'y_test.npy')
print('Best model:', best_name)
print(classification_report(y_test, results[best_name]['pred'], target_names=['Real', 'Fake']))
""".strip()),
]


# ----------------------------------------------------------------------
# Notebook 5 — Optimization & Inference
# ----------------------------------------------------------------------
NB5 = [
    ("md", "# 05 — Optimization & Inference\n"
           "Notebook nay bao phu **Buoc 17 → 18**: grid search Random Forest,\n"
           "luu model va inference end-to-end tren 5 mau ngau nhien."),
    ("code", COMMON_IMPORTS),
    ("code", """
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
from models import RandomForestScratch

X_train_scaled = np.load(CACHE_DIR / 'X_train_scaled.npy')
X_test_scaled  = np.load(CACHE_DIR / 'X_test_scaled.npy')
y_train = np.load(CACHE_DIR / 'y_train.npy')
y_test  = np.load(CACHE_DIR / 'y_test.npy')
""".strip()),
    ("md", "## Buoc 17 — Grid Search RandomForest (5-Fold CV)\n"
           "Co the bo bot cau hinh neu can chay nhanh hon."),
    ("code", """
param_grid = {'max_depth': [10, 15], 'n_estimators': [50, 100]}
kf = KFold(n_splits=3, shuffle=True, random_state=42)
best_score, best_params, grid_log = 0.0, {}, []

for md_ in param_grid['max_depth']:
    for ne in param_grid['n_estimators']:
        acc_s, f1_s = [], []
        for tr_idx, val_idx in kf.split(X_train_scaled):
            rf = RandomForestScratch(n_estimators=ne, max_depth=md_, random_state=42)
            rf.fit(X_train_scaled[tr_idx], y_train[tr_idx])
            preds = rf.predict(X_train_scaled[val_idx])
            acc_s.append(accuracy_score(y_train[val_idx], preds))
            f1_s.append(f1_score(y_train[val_idx], preds, zero_division=0))
        cv_f1, cv_acc = float(np.mean(f1_s)), float(np.mean(acc_s))
        grid_log.append({'max_depth': md_, 'n_estimators': ne,
                         'CV_Acc': round(cv_acc, 4), 'CV_F1': round(cv_f1, 4)})
        if cv_f1 > best_score:
            best_score, best_params = cv_f1, {'max_depth': md_, 'n_estimators': ne}
print('Best params:', best_params, '| Best CV F1:', round(best_score, 4))
pd.DataFrame(grid_log)
""".strip()),
    ("md", "## Buoc 18 — Load best model + inference"),
    ("code", """
best_model = joblib.load(MODEL_DIR / 'best_model.pkl')
preprocessor = joblib.load(MODEL_DIR / 'preprocessor.pkl')
outlier_bounds = joblib.load(MODEL_DIR / 'outlier_bounds.pkl')
feature_list = joblib.load(MODEL_DIR / 'feature_list.pkl')
y_pred = best_model.predict(X_test_scaled)
print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))
""".strip()),
    ("code", """
def apply_bounds(X_df, bounds):
    out = X_df.copy()
    for col, (lo, hi) in bounds.items():
        if col in out.columns:
            out[col] = out[col].clip(lo, hi)
    return out

X_test_raw = pd.read_pickle(CACHE_DIR / 'X_test_raw.pkl')
rng = np.random.default_rng(99)
idx = rng.choice(len(X_test_raw), size=5, replace=False)
X_s = X_test_raw.iloc[idx]
X_sp = preprocessor.transform(apply_bounds(X_s, outlier_bounds))
y_ps = best_model.predict(X_sp)
y_pb = best_model.predict_proba(X_sp)[:, 1]
y_ac = y_test[idx]
pd.DataFrame({
    'Thuc te':     ['Fake' if v == 1 else 'Real' for v in y_ac],
    'Du doan':     ['Fake' if v == 1 else 'Real' for v in y_ps],
    'XS Fake (%)': [f'{p * 100:.1f}%' for p in y_pb],
    'Ket qua':     ['OK' if a == p else 'MISS' for a, p in zip(y_ac, y_ps)],
})
""".strip()),
]


NOTEBOOKS = [
    ("01_EDA.ipynb", NB1),
    ("02_Preprocessing.ipynb", NB2),
    ("03_Training.ipynb", NB3),
    ("04_Evaluation.ipynb", NB4),
    ("05_Optimization.ipynb", NB5),
]


def main() -> None:
    for filename, cells in NOTEBOOKS:
        nb = make_nb(cells)
        path = NB_DIR / filename
        with path.open("w", encoding="utf-8") as fp:
            nbf.write(nb, fp)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
