"""Sinh 5 notebook chua chinh xac code 18 buoc cua `run_pipeline_instagram.py`.

Cach dung:
    python build_notebooks.py

Moi notebook chay doc lap, sinh ra cung cache/outputs/saved_models nhu pipeline:
    01_EDA.ipynb           — Buoc 1 -> 4
    02_Preprocessing.ipynb — Buoc 5 -> 8
    03_Training.ipynb      — Buoc 9 -> 12
    04_Evaluation.ipynb    — Buoc 13 -> 16
    05_Optimization.ipynb  — Buoc 17 -> 18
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


# ======================================================================
# Cell setup dung chung cho moi notebook (khop voi pipeline).
# Khac biet duy nhat so voi pipeline: KHONG dung backend 'Agg' (de hien
# thi inline trong Jupyter), va them dong them ROOT vao sys.path khi chay
# tu thu muc `notebooks/`.
# ======================================================================
SETUP = r"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, confusion_matrix, precision_recall_curve,
    average_precision_score, classification_report,
)

warnings.filterwarnings('ignore')
plt.style.use('dark_background')
sns.set_context('notebook', font_scale=1.05)
%matplotlib inline

ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
DATA_PATH = ROOT / 'datashet' / 'instagram.csv'
OUT_DIR   = ROOT / 'outputs'
CACHE_DIR = ROOT / 'cache'
MODEL_DIR = ROOT / 'saved_models'
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COLORS = {'real': '#06d6a0', 'fake': '#ef476f'}
LABEL  = 'fake'
""".strip()


# ----------------------------------------------------------------------
# NOTEBOOK 01 — EDA (Buoc 1 -> 4)
# ----------------------------------------------------------------------
NB1: list[tuple[str, str]] = [
    ("md", "# 01 — EDA: Instagram Fake Account Detector\n"
           "Notebook nay chay **Buoc 1 -> 4** cua pipeline:\n"
           "- Load dataset va chuan hoa ten cot\n"
           "- Class distribution + Missing values\n"
           "- Histogram, Boxplot, Correlation heatmap\n"
           "- PCA 2D + DBSCAN/KMeans clustering"),

    ("md", "## Setup"),
    ("code", SETUP),

    ("md", "## Buoc 1 — Load Data"),
    ("code", r"""
df = pd.read_csv(DATA_PATH)

# Chuan hoa ten cot (bo dau cach, ky tu dac biet)
df.columns = (df.columns
              .str.strip()
              .str.replace(' ', '_')
              .str.replace('/', '_')
              .str.replace('#', 'num_')
              .str.replace('==', '_eq_'))

# Dat lai ten ro rang hon
RENAME = {
    'profile_pic':          'profile_pic',
    'nums_length_username': 'digit_ratio_username',
    'fullname_words':       'fullname_words',
    'nums_length_fullname': 'digit_ratio_fullname',
    'name_eq_username':     'name_eq_username',
    'description_length':   'description_length',
    'external_URL':         'external_url',
    'private':              'private',
    'num_posts':            'num_posts',
    'num_followers':        'num_followers',
    'num_follows':          'num_follows',
    'fake':                 'fake',
}
df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})

print(f'Shape: {df.shape}')
print(f'Columns: {df.columns.tolist()}')
print(f'Missing values: {df.isnull().sum().sum()}')
df.head()
""".strip()),

    ("md", "## Buoc 2 — Class Distribution + Missing Values"),
    ("code", r"""
counts = df[LABEL].value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(['Real (0)', 'Fake (1)'], counts.values,
            color=[COLORS['real'], COLORS['fake']], edgecolor='white', width=0.55)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 30, f'{v:,}', ha='center', fontweight='bold', fontsize=13)
axes[0].set_title('Phan phoi nhan (Class Distribution)', fontsize=13)
axes[0].set_ylabel('So mau')
axes[0].set_ylim(0, max(counts.values) * 1.15)

axes[1].pie(counts.values, labels=['Real', 'Fake'],
            colors=[COLORS['real'], COLORS['fake']],
            autopct='%1.1f%%', startangle=90, explode=(0.04, 0.04),
            textprops={'color': 'white', 'fontsize': 13},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[1].set_title('Ti le lop (50/50 Can bang)', fontsize=13)

plt.suptitle('Instagram Dataset — 5.000 mau, Can bang hoan hao', fontsize=14)
plt.tight_layout()
plt.savefig(OUT_DIR / '01_label_distribution.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("code", r"""
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(df.isnull(), cbar=False, cmap='YlOrRd', ax=axes[0], yticklabels=False)
axes[0].set_title('Vi tri gia tri khuyet')
miss = (df.isnull().mean() * 100).sort_values(ascending=True)
axes[1].barh(miss.index, miss.values, color='#06d6a0')
axes[1].set_xlabel('Missing Rate (%)')
axes[1].set_title('Khong co gia tri khuyet (0%)')
axes[1].text(0.5, 0.5, '0 Missing Values', transform=axes[1].transAxes,
             ha='center', va='center', fontsize=16, color='#06d6a0', fontweight='bold')
plt.suptitle(f'Missing Values: {df.isnull().sum().sum()} NaN tong cong', fontsize=13)
plt.tight_layout()
plt.savefig(OUT_DIR / '02_missing_values.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("md", "## Buoc 3 — EDA: Histogram + Boxplot + Correlation"),
    ("code", r"""
feature_cols = [c for c in df.columns if c != LABEL]
n_feat = len(feature_cols)
cols_grid = 4
rows_grid = (n_feat + cols_grid - 1) // cols_grid

fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(20, rows_grid * 3.5))
for i, col in enumerate(feature_cols):
    ax = axes.flat[i]
    for label, color, name in [(0, COLORS['real'], 'Real'), (1, COLORS['fake'], 'Fake')]:
        subset = df[df[LABEL] == label][col].dropna()
        ax.hist(subset, bins=30, alpha=0.55, color=color, density=True, label=name)
        if len(subset.unique()) > 5:
            try:
                subset.plot.kde(ax=ax, color=color, linewidth=2)
            except Exception:
                pass
    ax.set_title(col, fontsize=9, fontweight='bold')
    ax.legend(fontsize=7)
for j in range(i + 1, len(axes.flat)):
    axes.flat[j].set_visible(False)
plt.suptitle('Phan phoi dac trung: Real vs Fake — Instagram', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig(OUT_DIR / '03_histograms.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("code", r"""
total_outliers = 0
fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(20, rows_grid * 3.5))
for i, col in enumerate(feature_cols):
    ax = axes.flat[i]
    bp = ax.boxplot(
        [df[df[LABEL] == 0][col].dropna().values,
         df[df[LABEL] == 1][col].dropna().values],
        labels=['Real', 'Fake'], patch_artist=True,
        medianprops={'color': 'white', 'linewidth': 2}
    )
    bp['boxes'][0].set_facecolor(COLORS['real'])
    bp['boxes'][1].set_facecolor(COLORS['fake'])
    ax.set_title(col, fontsize=9, fontweight='bold')
    s = df[col].dropna()
    if len(s):
        Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
        IQR = Q3 - Q1
        total_outliers += int(((s < Q1 - 1.5 * IQR) | (s > Q3 + 1.5 * IQR)).sum())
for j in range(i + 1, len(axes.flat)):
    axes.flat[j].set_visible(False)
plt.suptitle(f'Boxplot — Phat hien ngoai le ({total_outliers} outliers, IQR rule)', fontsize=14)
plt.tight_layout()
plt.savefig(OUT_DIR / '04_boxplots.png', bbox_inches='tight', dpi=140)
plt.show()
print(f'Tong outliers theo IQR: {total_outliers}')
""".strip()),

    ("code", r"""
fig, ax = plt.subplots(figsize=(11, 9))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1, ax=ax, annot_kws={'size': 9})
ax.set_title('Ma tran tuong quan — Instagram Features', fontsize=14)
plt.tight_layout()
plt.savefig(OUT_DIR / '05_correlation.png', bbox_inches='tight', dpi=140)
plt.show()

corr[LABEL].drop(LABEL).sort_values(ascending=False)
""".strip()),

    ("md", "## Buoc 4 — PCA 2D + DBSCAN/KMeans Clustering"),
    ("code", r"""
X_viz_raw = df[feature_cols].values
X_viz = StandardScaler().fit_transform(X_viz_raw)
y_viz = df[LABEL].values

pca_2d  = PCA(n_components=2, random_state=42)
X_pca   = pca_2d.fit_transform(X_viz)
var_exp = pca_2d.explained_variance_ratio_ * 100

fig, ax = plt.subplots(figsize=(10, 7))
for label, color, name in [(0, COLORS['real'], 'Real'), (1, COLORS['fake'], 'Fake')]:
    m = y_viz == label
    ax.scatter(X_pca[m, 0], X_pca[m, 1], c=color,
               label=f'{name} (n={m.sum()})', alpha=0.45, s=15)
ax.set_xlabel(f'PC1 ({var_exp[0]:.1f}% phuong sai)')
ax.set_ylabel(f'PC2 ({var_exp[1]:.1f}% phuong sai)')
ax.set_title(f'PCA 2D — Tong {var_exp.sum():.1f}% phuong sai giai thich')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(OUT_DIR / '06_pca_scatter.png', bbox_inches='tight', dpi=140)
plt.show()
print(f'PC1={var_exp[0]:.1f}%, PC2={var_exp[1]:.1f}%')
""".strip()),

    ("code", r"""
db_labels = DBSCAN(eps=1.2, min_samples=10).fit_predict(X_pca)
km_labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_pca)
n_db  = len(set(db_labels)) - (1 if -1 in db_labels else 0)
noise = int((db_labels == -1).sum())

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, labels, title in [
    (axes[0], db_labels, f'DBSCAN ({n_db} cum, noise={noise})'),
    (axes[1], km_labels, 'KMeans (k=3)'),
]:
    sc = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', alpha=0.5, s=10)
    ax.set_title(title, fontsize=12)
    plt.colorbar(sc, ax=ax)
plt.suptitle('Phan cum khong giam sat — Instagram', fontsize=14)
plt.tight_layout()
plt.savefig(OUT_DIR / '07_clustering.png', bbox_inches='tight', dpi=140)
plt.show()
print(f'DBSCAN: {n_db} cum, noise = {noise}')
""".strip()),

    ("md", "Da hoan thanh **Buoc 1 -> 4**. Tiep theo mo `02_Preprocessing.ipynb`."),
]


# ----------------------------------------------------------------------
# NOTEBOOK 02 — Preprocessing (Buoc 5 -> 8)
# ----------------------------------------------------------------------
NB2: list[tuple[str, str]] = [
    ("md", "# 02 — Preprocessing\n"
           "Notebook nay chay **Buoc 5 -> 8** cua pipeline:\n"
           "- log1p cho count features\n"
           "- Train/Test split 80/20 stratified\n"
           "- IQR Winsorization (fit tren train)\n"
           "- SimpleImputer (median) + StandardScaler\n"
           "- Luu cache de cac notebook sau tai lai"),

    ("md", "## Setup + load lai data"),
    ("code", SETUP),
    ("code", r"""
df = pd.read_csv(DATA_PATH)
df.columns = (df.columns.str.strip()
              .str.replace(' ', '_').str.replace('/', '_')
              .str.replace('#', 'num_').str.replace('==', '_eq_'))
df = df.rename(columns={
    'nums_length_username': 'digit_ratio_username',
    'nums_length_fullname': 'digit_ratio_fullname',
    'external_URL':         'external_url',
})
feature_cols = [c for c in df.columns if c != LABEL]
print('Shape:', df.shape)
df.head()
""".strip()),

    ("md", "## Buoc 5 — Feature Engineering: log1p cho count features"),
    ("code", r"""
COUNT_COLS = ['num_posts', 'num_followers', 'num_follows']
df_fe = df.copy()

for col in COUNT_COLS:
    if col in df_fe.columns:
        df_fe[f'log1p_{col}'] = np.log1p(df_fe[col])
        print(f"  log1p_{col}: mean={df_fe[f'log1p_{col}'].mean():.3f}, "
              f"max_raw={df_fe[col].max():,.0f} -> max_log={df_fe[f'log1p_{col}'].max():.2f}")

BASE_FEATURES  = [c for c in feature_cols if c not in COUNT_COLS]
LOG_FEATURES   = [f'log1p_{c}' for c in COUNT_COLS if f'log1p_{c}' in df_fe.columns]
FINAL_FEATURES = BASE_FEATURES + LOG_FEATURES

print('\nFeatures goc giu lai    :', BASE_FEATURES)
print('Features log1p them vao :', LOG_FEATURES)
print('Tong features           :', len(FINAL_FEATURES))

joblib.dump(FINAL_FEATURES, CACHE_DIR / 'feature_list.pkl')

X = df_fe[FINAL_FEATURES]
y = df_fe[LABEL].astype(int).values
""".strip()),

    ("md", "## Buoc 6 — Train/Test Split 80/20 (stratified)"),
    ("code", r"""
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f'Train: {X_train_raw.shape} | Balance: {np.bincount(y_train)}')
print(f'Test : {X_test_raw.shape}  | Balance: {np.bincount(y_test)}')
""".strip()),

    ("md", "## Buoc 7 — Outlier Capping (IQR Winsorization)\n"
           "Fit `bounds` chi tren train, sau do apply len test de tranh data leakage."),
    ("code", r"""
def cap_outliers_iqr(X_df, numeric_cols):
    bounds, X_c = {}, X_df.copy()
    for col in numeric_cols:
        s = X_c[col].dropna()
        if len(s) < 4:
            continue
        Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        bounds[col] = (lo, hi)
        X_c[col] = X_c[col].clip(lo, hi)
    return X_c, bounds


def apply_bounds(X_df, bounds):
    X_c = X_df.copy()
    for col, (lo, hi) in bounds.items():
        if col in X_c.columns:
            X_c[col] = X_c[col].clip(lo, hi)
    return X_c


cap_cols = LOG_FEATURES + [c for c in BASE_FEATURES
                            if c not in ['profile_pic', 'name_eq_username',
                                         'external_url', 'private']]
X_train_capped, outlier_bounds = cap_outliers_iqr(X_train_raw, cap_cols)
X_test_capped  = apply_bounds(X_test_raw, outlier_bounds)
print(f'Fitted bounds tren {len(outlier_bounds)} cot: {list(outlier_bounds)}')
""".strip()),

    ("md", "## Buoc 8 — Preprocessing: Median Imputer + StandardScaler"),
    ("code", r"""
preprocessor = ColumnTransformer(
    transformers=[('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler()),
    ]), FINAL_FEATURES)],
    remainder='drop',
)

X_train_scaled = preprocessor.fit_transform(X_train_capped)
X_test_scaled  = preprocessor.transform(X_test_capped)
feature_names  = [n.replace('num__', '') for n in preprocessor.get_feature_names_out()]

print(f'X_train_scaled: {X_train_scaled.shape}')
print(f'X_test_scaled : {X_test_scaled.shape}')
print(f'NaN: train={int(np.isnan(X_train_scaled).sum())}, '
      f'test={int(np.isnan(X_test_scaled).sum())}')
""".strip()),

    ("md", "### Bieu do 8 — Phan phoi truoc & sau StandardScaler"),
    ("code", r"""
comp_feats = ['digit_ratio_username', 'description_length',
              'log1p_num_posts', 'log1p_num_followers', 'log1p_num_follows']
comp_idx = [FINAL_FEATURES.index(f) for f in comp_feats if f in FINAL_FEATURES]
n_comp = len(comp_idx)

fig, axes = plt.subplots(2, n_comp, figsize=(n_comp * 4, 8))
for j, fidx in enumerate(comp_idx):
    fname = FINAL_FEATURES[fidx]
    raw = pd.to_numeric(X_train_capped[fname], errors='coerce').dropna()
    axes[0, j].hist(raw, bins=40, color='#f77f00', alpha=0.85)
    axes[0, j].set_title(f'{fname}\n(truoc)', fontsize=8)
    axes[1, j].hist(X_train_scaled[:, fidx], bins=40, color='#00b4d8', alpha=0.85)
    axes[1, j].set_title(f'{fname}\n(sau scale)', fontsize=8)
axes[0, 0].set_ylabel('Truoc Scaling')
axes[1, 0].set_ylabel('Sau StandardScaler')
plt.suptitle('Bieu do 8: Phan phoi Truoc & Sau Chuan hoa (key features)', fontsize=13)
plt.tight_layout()
plt.savefig(OUT_DIR / '08_before_after_scaling.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("md", "### Bieu do 9 — Train/Test distribution"),
    ("code", r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, y_arr, title in [
    (axes[0], y_train, f'Train set (n={len(y_train):,})'),
    (axes[1], y_test,  f'Test set  (n={len(y_test):,})'),
]:
    cnt = np.bincount(y_arr)
    ax.bar(['Real (0)', 'Fake (1)'], cnt,
           color=[COLORS['real'], COLORS['fake']], edgecolor='white')
    for i, v in enumerate(cnt):
        ax.text(i, v + 5, f'{v:,}\n({v / len(y_arr) * 100:.1f}%)',
                ha='center', fontweight='bold')
    ax.set_title(title)
    ax.set_ylabel('So mau')
plt.suptitle('Bieu do 9: Phan bo Train/Test (Stratified 80/20)', fontsize=13)
plt.tight_layout()
plt.savefig(OUT_DIR / '09_train_test_split.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("md", "### Luu cache artifacts cho cac notebook sau"),
    ("code", r"""
np.save(CACHE_DIR / 'X_train_scaled.npy', X_train_scaled)
np.save(CACHE_DIR / 'y_train.npy',         y_train)
np.save(CACHE_DIR / 'X_test_scaled.npy',  X_test_scaled)
np.save(CACHE_DIR / 'y_test.npy',          y_test)
np.save(CACHE_DIR / 'feature_names.npy',  np.array(feature_names, dtype=object))
joblib.dump(preprocessor,   CACHE_DIR / 'preprocessor.pkl')
joblib.dump(outlier_bounds, CACHE_DIR / 'outlier_bounds.pkl')
X_test_raw.to_pickle(CACHE_DIR / 'X_test_raw.pkl')
print('Saved cache artifacts ->', CACHE_DIR)
""".strip()),

    ("md", "Da hoan thanh **Buoc 5 -> 8**. Tiep theo mo `03_Training.ipynb`."),
]


# ----------------------------------------------------------------------
# NOTEBOOK 03 — Training (Buoc 9 -> 12)
# ----------------------------------------------------------------------
NB3: list[tuple[str, str]] = [
    ("md", "# 03 — Training 6 Models From Scratch\n"
           "Notebook nay chay **Buoc 9 -> 12** cua pipeline:\n"
           "- Khoi tao 6 model viet bang NumPy\n"
           "- Train + predict + probability\n"
           "- Tao bang so sanh metrics + luu cache"),

    ("md", "## Setup + load cache tu notebook 02"),
    ("code", SETUP),
    ("code", r"""
from models import (
    LogisticRegressionScratch, DecisionTreeScratch, RandomForestScratch,
    SVMScratch, KNNScratch, GaussianNBScratch,
)

X_train_scaled = np.load(CACHE_DIR / 'X_train_scaled.npy')
X_test_scaled  = np.load(CACHE_DIR / 'X_test_scaled.npy')
y_train        = np.load(CACHE_DIR / 'y_train.npy')
y_test         = np.load(CACHE_DIR / 'y_test.npy')
feature_names  = np.load(CACHE_DIR / 'feature_names.npy', allow_pickle=True).tolist()
print('X_train_scaled:', X_train_scaled.shape)
print('X_test_scaled :', X_test_scaled.shape)
""".strip()),

    ("md", "## Buoc 9 — Khoi tao 6 mo hinh"),
    ("code", r"""
all_models = {
    'Logistic Regression': LogisticRegressionScratch(lr=0.05, n_iter=1000),
    'KNN':                 KNNScratch(k=5),
    'Naive Bayes':         GaussianNBScratch(),
    'Decision Tree':       DecisionTreeScratch(max_depth=10, random_state=42),
    'Random Forest':       RandomForestScratch(n_estimators=60, max_depth=10, random_state=42),
    'SVM':                 SVMScratch(lr=0.001, lambda_param=0.01, n_iter=1000),
}
list(all_models)
""".strip()),

    ("md", "## Buoc 10-11 — Train + Predict + Probability"),
    ("code", r"""
results = {}
for name, model in all_models.items():
    t0 = time.time()
    model.fit(X_train_scaled, y_train)
    fit_t = time.time() - t0

    t0 = time.time()
    y_pred  = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    pred_t  = time.time() - t0

    results[name] = {'model': model, 'pred': y_pred, 'proba': y_proba,
                     'fit_time': fit_t, 'pred_time': pred_t}
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, zero_division=0)
    print(f'  {name:22s}  Acc={acc:.4f}  F1={f1:.4f}  fit={fit_t:.2f}s')
""".strip()),

    ("md", "## Buoc 12 — Comparison DataFrame + Luu cache"),
    ("code", r"""
rows = []
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['proba'])
    rows.append({
        'Model':     name,
        'Accuracy':  round(accuracy_score(y_test, res['pred']), 4),
        'Precision': round(precision_score(y_test, res['pred'], zero_division=0), 4),
        'Recall':    round(recall_score(y_test, res['pred'], zero_division=0), 4),
        'F1-Score':  round(f1_score(y_test, res['pred'], zero_division=0), 4),
        'AUC':       round(auc(fpr, tpr), 4),
        'FitTime_s': round(res['fit_time'], 2),
    })

comparison_df = (pd.DataFrame(rows)
                 .sort_values('F1-Score', ascending=False)
                 .reset_index(drop=True))
comparison_df
""".strip()),

    ("code", r"""
serial_results = {name: {'pred': r['pred'], 'proba': r['proba'],
                          'fit_time': r['fit_time'], 'pred_time': r['pred_time']}
                  for name, r in results.items()}
joblib.dump(serial_results,                              CACHE_DIR / 'results.pkl')
joblib.dump({n: r['model'] for n, r in results.items()}, CACHE_DIR / 'trained_models.pkl')
comparison_df.to_csv(CACHE_DIR / 'comparison.csv', index=False)
print('Saved -> cache/results.pkl, trained_models.pkl, comparison.csv')
""".strip()),

    ("md", "Da hoan thanh **Buoc 9 -> 12**. Tiep theo mo `04_Evaluation.ipynb`."),
]


# ----------------------------------------------------------------------
# NOTEBOOK 04 — Evaluation (Buoc 13 -> 16)
# ----------------------------------------------------------------------
NB4: list[tuple[str, str]] = [
    ("md", "# 04 — Evaluation\n"
           "Notebook nay chay **Buoc 13 -> 16** cua pipeline:\n"
           "- Dashboard 4 panel\n"
           "- Classification report + Confusion Matrix Top 3\n"
           "- ROC curves\n"
           "- PR curves + Feature Importance"),

    ("md", "## Setup + load cache tu notebook 03"),
    ("code", SETUP),
    ("code", r"""
X_test_scaled = np.load(CACHE_DIR / 'X_test_scaled.npy')
y_test        = np.load(CACHE_DIR / 'y_test.npy')
feature_names = np.load(CACHE_DIR / 'feature_names.npy', allow_pickle=True).tolist()

trained_models = joblib.load(CACHE_DIR / 'trained_models.pkl')
serial_results = joblib.load(CACHE_DIR / 'results.pkl')

# Ghep `model` vao results de dung cho feature importance
results = {name: dict(serial_results[name], model=trained_models[name])
           for name in serial_results}

comparison_df = pd.read_csv(CACHE_DIR / 'comparison.csv')
comparison_df
""".strip()),

    ("md", "## Buoc 13 — Dashboard 4 Panel"),
    ("code", r"""
metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']

fig, axes = plt.subplots(2, 2, figsize=(17, 12))

# (1) Accuracy
df_s = comparison_df.sort_values('Accuracy', ascending=True)
colors_bar = ['#ef476f' if v >= 0.93 else '#ffd166' if v >= 0.88 else '#8b949e'
              for v in df_s['Accuracy']]
axes[0, 0].barh(df_s['Model'], df_s['Accuracy'], color=colors_bar)
axes[0, 0].set_title('Accuracy', fontsize=12)
axes[0, 0].set_xlim(0.5, 1)
axes[0, 0].axvline(0.9, color='white', linewidth=0.8, linestyle='--', alpha=0.5)
for i, v in enumerate(df_s['Accuracy']):
    axes[0, 0].text(v + 0.003, i, f'{v:.4f}', va='center', fontsize=9)

# (2) AUC
df_a = comparison_df.sort_values('AUC', ascending=True)
colors_auc = ['#ef476f' if v >= 0.97 else '#ffd166' if v >= 0.92 else '#8b949e'
              for v in df_a['AUC']]
axes[0, 1].barh(df_a['Model'], df_a['AUC'], color=colors_auc)
axes[0, 1].set_title('AUC-ROC', fontsize=12)
axes[0, 1].set_xlim(0.5, 1)
for i, v in enumerate(df_a['AUC']):
    axes[0, 1].text(v + 0.003, i, f'{v:.4f}', va='center', fontsize=9)

# (3) Grouped bar
x = np.arange(len(comparison_df))
w = 0.25
for i, (m, c) in enumerate(zip(['Precision', 'Recall', 'F1-Score'],
                                ['#06d6a0', '#ef476f', '#ffd166'])):
    axes[1, 0].bar(x + (i - 1) * w, comparison_df[m], width=w, label=m, color=c, alpha=0.85)
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(comparison_df['Model'], rotation=18, ha='right', fontsize=9)
axes[1, 0].set_ylim(0.5, 1.05)
axes[1, 0].legend()
axes[1, 0].set_title('Precision / Recall / F1-Score', fontsize=12)

# (4) Heatmap
mat = comparison_df.set_index('Model')[metric_cols]
sns.heatmap(mat, annot=True, fmt='.3f', cmap='YlGnBu', ax=axes[1, 1],
            vmin=0.5, vmax=1.0, cbar_kws={'shrink': 0.8})
axes[1, 1].set_title('Tong hop Metrics (Heatmap)', fontsize=12)

plt.suptitle('Dashboard: So sanh 6 mo hinh — Instagram Fake Account Detector', fontsize=16)
plt.tight_layout()
plt.savefig(OUT_DIR / '10_dashboard.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("md", "## Buoc 14 — Classification Report + Confusion Matrix Top 3"),
    ("code", r"""
best_name = comparison_df.iloc[0]['Model']
print(f'Best Model: {best_name}')
print(classification_report(y_test, results[best_name]['pred'],
                            target_names=['Real (0)', 'Fake (1)']))
""".strip()),

    ("code", r"""
top3 = comparison_df.head(3)['Model'].tolist()
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, name in zip(axes, top3):
    cm  = confusion_matrix(y_test, results[name]['pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
                annot_kws={'size': 15}, linewidths=0.5)
    acc = accuracy_score(y_test, results[name]['pred'])
    f1  = f1_score(y_test, results[name]['pred'], zero_division=0)
    ax.set_title(f'{name}\nAcc={acc:.3f}  F1={f1:.3f}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Du doan'); ax.set_ylabel('Thuc te')
plt.suptitle('Confusion Matrix — Top 3 Mo hinh', fontsize=14)
plt.tight_layout()
plt.savefig(OUT_DIR / '11_confusion_top3.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("md", "## Buoc 15 — ROC Curves"),
    ("code", r"""
PALETTE = ['#00b4d8', '#f77f00', '#06d6a0', '#ef476f', '#ffd166', '#a8dadc']
fig, ax = plt.subplots(figsize=(9, 7))
for (name, res), color in zip(results.items(), PALETTE):
    fpr, tpr, _ = roc_curve(y_test, res['proba'])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, linewidth=2.2, color=color, label=f'{name} (AUC={roc_auc:.3f})')
ax.plot([0, 1], [0, 1], '--', color='gray', linewidth=1)
ax.fill_between([0, 1], [0, 1], alpha=0.05, color='gray')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — 6 Mo hinh (Instagram Dataset)')
ax.legend(loc='lower right', fontsize=9)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / '12_roc.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("md", "## Buoc 16 — PR Curve + Feature Importance"),
    ("code", r"""
fig, ax = plt.subplots(figsize=(9, 7))
for name, color in zip(top3, ['#00b4d8', '#f77f00', '#06d6a0']):
    prec, rec, _ = precision_recall_curve(y_test, results[name]['proba'])
    ap = average_precision_score(y_test, results[name]['proba'])
    ax.plot(rec, prec, linewidth=2.2, color=color, label=f'{name} (AP={ap:.3f})')
ax.axhline(0.5, color='gray', linewidth=1, linestyle='--', label='Baseline')
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curves — Top 3 Mo hinh')
ax.legend(loc='lower left', fontsize=10)
plt.tight_layout()
plt.savefig(OUT_DIR / '13_pr_curve.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("code", r"""
fi_targets = [n for n in ['Logistic Regression', 'Decision Tree', 'Random Forest']
              if n in results]
fig, axes = plt.subplots(1, len(fi_targets), figsize=(7 * len(fi_targets), 7))
if len(fi_targets) == 1:
    axes = [axes]
for ax, name in zip(axes, fi_targets):
    m = results[name]['model']
    imp = np.abs(m.weights) if name == 'Logistic Regression' else m.feature_importances_
    top_k = min(len(imp), len(feature_names))
    order = np.argsort(imp)[-top_k:]
    highlight = {'profile_pic', 'digit_ratio_username', 'log1p_num_followers',
                 'description_length', 'log1p_num_posts'}
    colors_fi = ['#ef476f' if feature_names[o] in highlight else '#00b4d8'
                 for o in order]
    ax.barh(np.array(feature_names)[order], imp[order], color=colors_fi)
    ax.set_title(f'{name}\nTop {top_k} Features', fontsize=11, fontweight='bold')
    ax.set_xlabel('Importance Score')
plt.suptitle('Feature Importance — LR / DT / RF (Instagram Dataset)', fontsize=14)
plt.tight_layout()
plt.savefig(OUT_DIR / '14_feature_importance.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("md", "Da hoan thanh **Buoc 13 -> 16**. Tiep theo mo `05_Optimization.ipynb`."),
]


# ----------------------------------------------------------------------
# NOTEBOOK 05 — Optimization & Inference (Buoc 17 -> 18)
# ----------------------------------------------------------------------
NB5: list[tuple[str, str]] = [
    ("md", "# 05 — Optimization & Inference\n"
           "Notebook nay chay **Buoc 17 -> 18** cua pipeline:\n"
           "- Grid Search Random Forest (5-Fold CV)\n"
           "- Train final model + Save artifacts\n"
           "- End-to-end inference 5 mau ngau nhien"),

    ("md", "## Setup + load cache"),
    ("code", SETUP),
    ("code", r"""
from models import RandomForestScratch

X_train_scaled = np.load(CACHE_DIR / 'X_train_scaled.npy')
X_test_scaled  = np.load(CACHE_DIR / 'X_test_scaled.npy')
y_train        = np.load(CACHE_DIR / 'y_train.npy')
y_test         = np.load(CACHE_DIR / 'y_test.npy')

preprocessor   = joblib.load(CACHE_DIR / 'preprocessor.pkl')
outlier_bounds = joblib.load(CACHE_DIR / 'outlier_bounds.pkl')
FINAL_FEATURES = joblib.load(CACHE_DIR / 'feature_list.pkl')
X_test_raw     = pd.read_pickle(CACHE_DIR / 'X_test_raw.pkl')

print('Shapes:', X_train_scaled.shape, X_test_scaled.shape)
""".strip()),

    ("md", "## Buoc 17 — Hyperparameter Tuning (Grid Search + 5-Fold CV)\n"
           "Khop voi pipeline: `max_depth = [5, 10, 15, 20]`, "
           "`n_estimators = [50, 100, 150]`, 5-fold CV.\n\n"
           "Note: cell nay co the chay vai chuc giay den vai phut "
           "(60 lan fit Random Forest from-scratch)."),
    ("code", r"""
param_grid = {'max_depth': [5, 10, 15, 20], 'n_estimators': [50, 100, 150]}
kf = KFold(n_splits=5, shuffle=True, random_state=42)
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
        avg_acc = float(np.mean(acc_s))
        avg_f1  = float(np.mean(f1_s))
        grid_log.append({'max_depth': md_, 'n_estimators': ne,
                         'CV_Acc': round(avg_acc, 4), 'CV_F1': round(avg_f1, 4)})
        print(f'  max_depth={md_:2d}, n_estimators={ne:3d} -> CV Acc={avg_acc:.4f}, F1={avg_f1:.4f}')
        if avg_f1 > best_score:
            best_score, best_params = avg_f1, {'max_depth': md_, 'n_estimators': ne}

print(f'\nBest params: {best_params} | Best CV F1: {best_score:.4f}')
pd.DataFrame(grid_log).sort_values('CV_F1', ascending=False).reset_index(drop=True)
""".strip()),

    ("md", "## Buoc 18 — Train final model + Save + Inference"),
    ("code", r"""
final_model = RandomForestScratch(**best_params, random_state=42)
final_model.fit(X_train_scaled, y_train)

y_pred_final = final_model.predict(X_test_scaled)
test_acc = accuracy_score(y_test, y_pred_final)
test_f1  = f1_score(y_test, y_pred_final, zero_division=0)
print(f'Final model — Acc={test_acc:.4f}, F1={test_f1:.4f}\n')
print(classification_report(y_test, y_pred_final, target_names=['Real', 'Fake']))
""".strip()),

    ("code", r"""
joblib.dump(final_model,    MODEL_DIR / 'best_model.pkl')
joblib.dump(preprocessor,   MODEL_DIR / 'preprocessor.pkl')
joblib.dump(outlier_bounds, MODEL_DIR / 'outlier_bounds.pkl')
joblib.dump(FINAL_FEATURES, MODEL_DIR / 'feature_list.pkl')
print('Saved ->', MODEL_DIR)
""".strip()),

    ("md", "### End-to-end inference 5 mau ngau nhien"),
    ("code", r"""
def apply_bounds(X_df, bounds):
    out = X_df.copy()
    for col, (lo, hi) in bounds.items():
        if col in out.columns:
            out[col] = out[col].clip(lo, hi)
    return out


rng = np.random.default_rng(99)
idx = rng.choice(len(X_test_raw), size=5, replace=False)
X_s  = X_test_raw.iloc[idx]
X_sc = apply_bounds(X_s, outlier_bounds)
X_sp = preprocessor.transform(X_sc)
y_ps = final_model.predict(X_sp)
y_pb = final_model.predict_proba(X_sp)[:, 1]
y_ac = y_test[idx]

res_df = pd.DataFrame({
    'Thuc te':     ['Fake' if v == 1 else 'Real' for v in y_ac],
    'Du doan':     ['Fake' if v == 1 else 'Real' for v in y_ps],
    'XS Fake (%)': [f'{p * 100:.1f}%' for p in y_pb],
    'Ket qua':     ['OK' if a == p else 'MISS' for a, p in zip(y_ac, y_ps)],
})
res_df
""".strip()),

    ("md", "## Tong ket"),
    ("code", r"""
print('=' * 65)
print('TONG KET — Instagram Fake Account Detector')
print('=' * 65)
print(f"Train/Test: {len(y_train):,} / {len(y_test):,} (80/20, stratified)")
print(f"Best model: RandomForest(max_depth={best_params['max_depth']}, "
      f"n_estimators={best_params['n_estimators']})")
print(f"CV F1     : {best_score:.4f}")
print(f"Test Acc  : {test_acc:.4f}")
print(f"Test F1   : {test_f1:.4f}")
print(f"Outputs   : {OUT_DIR}")
print(f"Models    : {MODEL_DIR}")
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
