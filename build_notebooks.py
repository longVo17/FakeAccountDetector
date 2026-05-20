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
# SETUP dung chung cho notebooks 01 va 02 (dung instagram_raw.csv)
SETUP_RAW = r"""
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
from sklearn.preprocessing import StandardScaler, OneHotEncoder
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
DATA_PATH = ROOT / 'datashet' / 'instagram_raw.csv'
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

# SETUP dung cho notebooks 03, 04, 05 (van dung instagram.csv qua cache)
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
# NOTEBOOK 01 — EDA (Buoc 1 -> 4) — dung instagram_raw.csv
# ----------------------------------------------------------------------
NB1: list[tuple[str, str]] = [
    ("md", "# 01 — EDA: Instagram Fake Account Detector\n"
           "Notebook nay chay **Buoc 1 -> 4** cua pipeline (dung `instagram_raw.csv`):\n"
           "- Load dataset, chuan hoa ten cot\n"
           "- Phan tich phan bo nhan (mat can bang)\n"
           "- Phan tich gia tri khuyet (Missing Values)\n"
           "- Histogram, Boxplot, Correlation heatmap (xu ly categorical)\n"
           "- PCA 2D + DBSCAN/KMeans clustering"),

    ("md", "## Setup"),
    ("code", SETUP_RAW),

    # ------------------------------------------------------------------
    # BUOC 1 — Load Data
    # ------------------------------------------------------------------
    ("md", "## Buoc 1 — Load Data & Chuan Hoa Ten Cot"),
    ("code", r"""
df = pd.read_csv(DATA_PATH)

# Chuan hoa ten cot: bo dau cach, ky tu dac biet
df.columns = (df.columns
              .str.strip()
              .str.replace(' ', '_')
              .str.replace('/', '_')
              .str.replace('#', 'num_')
              .str.replace('==', '_eq_'))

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
    'account_type':         'account_type',
    'platform':             'platform',
    'username_pattern':     'username_pattern',
    'fake':                 'fake',
}
df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})

# Xac dinh cac nhom cot
CAT_COLS  = [c for c in ['username_pattern'] if c in df.columns]
NUM_COLS  = [c for c in df.columns if c not in CAT_COLS + [LABEL]]

print(f'Shape          : {df.shape}')
print(f'Columns        : {df.columns.tolist()}')
print(f'Kieu so (num)  : {NUM_COLS}')
print(f'Kieu phan loai : {CAT_COLS}')
print(f'Missing values : {df.isnull().sum().sum()}')
df.head()
""".strip()),

    # ------------------------------------------------------------------
    # BUOC 2 — Class Distribution + Missing Values
    # ------------------------------------------------------------------
    ("md", "## Buoc 2 — Phan Bo Nhan & Gia Tri Khuyet"),

    ("md", "### 2a. Phan Bo Nhan — Mat Can Bang"),
    ("code", r"""
counts = df[LABEL].value_counts().sort_index()
n_real, n_fake = counts[0], counts[1]
n_total = len(df)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Bar chart
bars = axes[0].bar(
    ['Real (0)', 'Fake (1)'], [n_real, n_fake],
    color=[COLORS['real'], COLORS['fake']], edgecolor='white', width=0.55
)
for bar, v in zip(bars, [n_real, n_fake]):
    axes[0].text(bar.get_x() + bar.get_width()/2, v + 30,
                 f'{v:,}\n({v/n_total*100:.1f}%)',
                 ha='center', fontweight='bold', fontsize=12)
axes[0].set_title('Phan Phoi Nhan (Class Distribution)', fontsize=13)
axes[0].set_ylabel('So Mau')
axes[0].set_ylim(0, max(n_real, n_fake) * 1.2)
axes[0].axhline(n_total / 2, color='white', ls='--', lw=1.2, alpha=0.5,
                label='Duong can bang ly tuong')
axes[0].legend(fontsize=9)

# Pie chart
axes[1].pie(
    [n_real, n_fake],
    labels=[f'Real (0)\n{n_real:,}', f'Fake (1)\n{n_fake:,}'],
    colors=[COLORS['real'], COLORS['fake']],
    autopct='%1.1f%%', startangle=90, explode=(0.04, 0.08),
    textprops={'color': 'white', 'fontsize': 12},
    wedgeprops={'edgecolor': 'white', 'linewidth': 2}
)
axes[1].set_title('Ti Le Lop (Mat Can Bang)', fontsize=13)

plt.suptitle(
    f'Dataset: {n_total:,} mau  |  Ti le mat can bang ~{n_real/n_fake:.2f}:1  '
    f'(Real:Fake)  →  Can dung SMOTE',
    fontsize=13
)
plt.tight_layout()
plt.savefig(OUT_DIR / '01_label_distribution.png', bbox_inches='tight', dpi=140)
plt.show()
print(f'Real (0): {n_real:,} ({n_real/n_total*100:.1f}%)')
print(f'Fake (1): {n_fake:,} ({n_fake/n_total*100:.1f}%)')
print(f'Ti le mat can bang: {n_real/n_fake:.2f}:1')
""".strip()),

    ("md", "### 2b. Phan Tich Gia Tri Khuyet (Missing Values)"),
    ("code", r"""
total_nan = df.isnull().sum().sum()
miss_rate = (df.isnull().mean() * 100).sort_values(ascending=False)
miss_cols = miss_rate[miss_rate > 0]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Heatmap vi tri NaN
sns.heatmap(df.isnull(), cbar=False, cmap='YlOrRd', ax=axes[0], yticklabels=False)
axes[0].set_title(f'Vi Tri Gia Tri Khuyet ({total_nan} NaN tong cong)', fontsize=12)
axes[0].set_xlabel('Cot')

# Bar chart ty le missing theo cot
colors_miss = ['#ef476f' if v >= 10 else '#ffd166' if v >= 5 else '#8b949e'
               for v in miss_rate.values]
axes[1].barh(miss_rate.index, miss_rate.values, color=colors_miss)
for i, (col, v) in enumerate(miss_rate.items()):
    if v > 0:
        axes[1].text(v + 0.1, i, f'{v:.1f}%', va='center', fontsize=8)
axes[1].set_xlabel('Missing Rate (%)')
axes[1].set_title('Ti Le Gia Tri Khuyet Theo Tung Cot', fontsize=12)
axes[1].axvline(5, color='#ffd166', ls='--', lw=1, alpha=0.7, label='5%')
axes[1].axvline(10, color='#ef476f', ls='--', lw=1, alpha=0.7, label='10%')
axes[1].legend(fontsize=9)

plt.suptitle(
    f'Missing Values: {total_nan} NaN  |  {len(miss_cols)} cot bi khuyet / {df.shape[1]} cot  '
    f'|  Ty le tong the: {total_nan/(df.shape[0]*df.shape[1])*100:.1f}%',
    fontsize=12
)
plt.tight_layout()
plt.savefig(OUT_DIR / '02_missing_values.png', bbox_inches='tight', dpi=140)
plt.show()
print('Chi tiet NaN:')
print(df.isnull().sum()[df.isnull().sum() > 0].to_string())
""".strip()),

    ("md", "### 2c. Phan Tich Cac Cot Phan Loai (Categorical)"),
    ("code", r"""
if CAT_COLS:
    n_cat = len(CAT_COLS)
    fig, axes = plt.subplots(1, n_cat * 2, figsize=(7 * n_cat, 5))
    if n_cat == 1:
        axes = [axes[0], axes[1]]
    for i, col in enumerate(CAT_COLS):
        ax_bar = axes[i * 2]
        ax_pie = axes[i * 2 + 1]
        vc = df[col].value_counts()
        palette = ['#06d6a0', '#ef476f', '#ffd166', '#00b4d8', '#a8dadc']
        ax_bar.bar(vc.index, vc.values, color=palette[:len(vc)], edgecolor='white')
        for j, (cat, v) in enumerate(vc.items()):
            ax_bar.text(j, v + 20, f'{v:,}', ha='center', fontweight='bold', fontsize=10)
        ax_bar.set_title(f'Phan Bo: {col}', fontsize=11)
        ax_bar.set_ylabel('So Mau')
        ax_pie.pie(vc.values, labels=vc.index, autopct='%1.1f%%',
                   colors=palette[:len(vc)], startangle=90,
                   textprops={'color': 'white', 'fontsize': 10},
                   wedgeprops={'edgecolor': 'white'})
        ax_pie.set_title(f'Ti Le: {col}', fontsize=11)
    plt.suptitle(f'Phan Tich Cot Phan Loai ({n_cat} cot)  →  Can dung One-Hot Encoding', fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '02b_categorical_dist.png', bbox_inches='tight', dpi=140)
    plt.show()
    for col in CAT_COLS:
        print(f'{col}: {df[col].value_counts().to_dict()}')
else:
    print('Khong co cot phan loai.')
""".strip()),

    # ------------------------------------------------------------------
    # BUOC 3 — EDA: Histogram + Boxplot + Correlation
    # ------------------------------------------------------------------
    ("md", "## Buoc 3 — EDA: Histogram, Boxplot & Tuong Quan"),

    ("md", "### 3a. Histogram + KDE (chi cot so)"),
    ("code", r"""
# Chi ve histogram cho cac cot so (bo qua categorical)
num_feature_cols = [c for c in NUM_COLS if df[c].dtype != object]
cols_grid = 4
rows_grid = (len(num_feature_cols) + cols_grid - 1) // cols_grid

fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(20, rows_grid * 3.5))
for i, col in enumerate(num_feature_cols):
    ax = axes.flat[i]
    for label_val, color, name in [(0, COLORS['real'], 'Real'), (1, COLORS['fake'], 'Fake')]:
        subset = df[df[LABEL] == label_val][col].dropna()
        ax.hist(subset, bins=30, alpha=0.55, color=color, density=True, label=name)
        if subset.nunique() > 5:
            try:
                subset.plot.kde(ax=ax, color=color, linewidth=2)
            except Exception:
                pass
    n_nan = df[col].isnull().sum()
    title = f'{col}' + (f'\n({n_nan} NaN)' if n_nan > 0 else '')
    ax.set_title(title, fontsize=8, fontweight='bold')
    ax.legend(fontsize=7)
for j in range(i + 1, len(axes.flat)):
    axes.flat[j].set_visible(False)
plt.suptitle('Phan Phoi Dac Trung So: Real vs Fake (bao gom cot co NaN)', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(OUT_DIR / '03_histograms.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    ("md", "### 3b. Boxplot — Phat Hien Ngoai Le"),
    ("code", r"""
total_outliers = 0
fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(20, rows_grid * 3.5))
for i, col in enumerate(num_feature_cols):
    ax = axes.flat[i]
    data_real = df[df[LABEL] == 0][col].dropna().values
    data_fake = df[df[LABEL] == 1][col].dropna().values
    if len(data_real) > 0 and len(data_fake) > 0:
        bp = ax.boxplot(
            [data_real, data_fake],
            labels=['Real', 'Fake'], patch_artist=True,
            medianprops={'color': 'white', 'linewidth': 2}
        )
        bp['boxes'][0].set_facecolor(COLORS['real'])
        bp['boxes'][1].set_facecolor(COLORS['fake'])
    s = df[col].dropna()
    if len(s) > 3:
        Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
        IQR = Q3 - Q1
        n_out = int(((s < Q1 - 1.5*IQR) | (s > Q3 + 1.5*IQR)).sum())
        total_outliers += n_out
        ax.set_title(f'{col}\n({n_out} outliers)', fontsize=8, fontweight='bold')
    else:
        ax.set_title(col, fontsize=8)
for j in range(i + 1, len(axes.flat)):
    axes.flat[j].set_visible(False)
plt.suptitle(f'Boxplot — Phat Hien Ngoai Le (Tong: {total_outliers} outliers, IQR rule)', fontsize=14)
plt.tight_layout()
plt.savefig(OUT_DIR / '04_boxplots.png', bbox_inches='tight', dpi=140)
plt.show()
print(f'Tong outliers theo IQR: {total_outliers}')
""".strip()),

    ("md", "### 3c. Ma Tran Tuong Quan (chi cot so)"),
    ("code", r"""
# Tinh tuong quan chi tren cot so
num_df = df[num_feature_cols + [LABEL]]
corr = num_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1, ax=ax, annot_kws={'size': 8})
ax.set_title(f'Ma Tran Tuong Quan Pearson ({len(num_feature_cols)} dac trung so)', fontsize=14)
plt.tight_layout()
plt.savefig(OUT_DIR / '05_correlation.png', bbox_inches='tight', dpi=140)
plt.show()

print('Tuong quan voi nhan (fake):')
print(corr[LABEL].drop(LABEL).sort_values(ascending=False).to_string())
""".strip()),

    # ------------------------------------------------------------------
    # BUOC 4 — PCA 2D + Clustering (dung imputer cho NaN)
    # ------------------------------------------------------------------
    ("md", "## Buoc 4 — PCA 2D + DBSCAN/KMeans Clustering"),
    ("code", r"""
# Dien NaN tam de PCA (chi trong EDA, khong luu vao cache)
from sklearn.impute import SimpleImputer
imp_tmp = SimpleImputer(strategy='median')
X_viz_raw = df[num_feature_cols].values
X_viz_imp = imp_tmp.fit_transform(X_viz_raw)
X_viz     = StandardScaler().fit_transform(X_viz_imp)
y_viz     = df[LABEL].values

pca_2d  = PCA(n_components=2, random_state=42)
X_pca   = pca_2d.fit_transform(X_viz)
var_exp = pca_2d.explained_variance_ratio_ * 100

fig, ax = plt.subplots(figsize=(10, 7))
for lv, color, name in [(0, COLORS['real'], 'Real'), (1, COLORS['fake'], 'Fake')]:
    m = y_viz == lv
    ax.scatter(X_pca[m, 0], X_pca[m, 1], c=color,
               label=f'{name} (n={m.sum()})', alpha=0.45, s=15)
ax.set_xlabel(f'PC1 ({var_exp[0]:.1f}% phuong sai)')
ax.set_ylabel(f'PC2 ({var_exp[1]:.1f}% phuong sai)')
ax.set_title(f'PCA 2D — Tong {var_exp.sum():.1f}% phuong sai giai thich')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(OUT_DIR / '06_pca_scatter.png', bbox_inches='tight', dpi=140)
plt.show()
print(f'PC1={var_exp[0]:.1f}%,  PC2={var_exp[1]:.1f}%')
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
plt.suptitle('Phan Cum Khong Giam Sat — Instagram', fontsize=14)
plt.tight_layout()
plt.savefig(OUT_DIR / '07_clustering.png', bbox_inches='tight', dpi=140)
plt.show()
print(f'DBSCAN: {n_db} cum, noise = {noise}')
""".strip()),

    ("md", "## Tong Ket EDA\n"
           "- **Mat can bang nhan**: Real > Fake → can SMOTE trong Preprocessing\n"
           "- **Gia tri khuyet**: Co NaN tai nhieu cot so → can Imputer\n"
           "- **Cot phan loai** (`account_type`, `platform`): chua la so → can One-Hot Encoding\n"
           "- **Outlier**: Co nhieu ngoai le tai cac cot count → can IQR Capping\n\n"
           "=> Tiep theo mo `02_Preprocessing.ipynb`."),
]


# ----------------------------------------------------------------------
# NOTEBOOK 02 — Preprocessing (Buoc 1 -> 6) — dung instagram_raw.csv
# Quy trinh: TrainTest Split → IQR Capping → Missing Imputation
#            → One-Hot Encoding → log1p FE → StandardScaler → SMOTE
# ----------------------------------------------------------------------
NB2: list[tuple[str, str]] = [
    ("md", "# 02 — Tien Xu Ly Du Lieu (Preprocessing)\n"
           "Notebook nay chay quy trinh **6 buoc** tien xu ly cho `instagram_raw.csv`:\n"
           "1. Chia tap du lieu (Train/Test Split 80/20)\n"
           "2. Xu ly ngoai le (IQR Winsorization)\n"
           "3. Xu ly gia tri khuyet (Median Imputer cho so, Mode cho phan loai)\n"
           "4. Ma hoa dac trung phan loai (One-Hot Encoding)\n"
           "5. Bien doi dac trung (log1p cho count features) + StandardScaler\n"
           "6. Can bang lop (SMOTE) + bieu do truoc/sau"),

    ("md", "## Setup + Load Data"),
    ("code", SETUP_RAW),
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

# Xac dinh cac nhom cot
CAT_COLS = [c for c in ['username_pattern'] if c in df.columns]
NUM_COLS = [c for c in df.columns if c not in CAT_COLS + [LABEL]]

print(f'Shape: {df.shape}')
print(f'Cot so  ({len(NUM_COLS)}): {NUM_COLS}')
print(f'Cot phan loai ({len(CAT_COLS)}): {CAT_COLS}')
print(f'Missing: {df.isnull().sum().sum()}')
print(f'Label dist: {df[LABEL].value_counts().to_dict()}')
df.head()
""".strip()),

    # ------------------------------------------------------------------
    # BUOC 1 — Train/Test Split
    # ------------------------------------------------------------------
    ("md", "## Buoc 1 — Chia Tap Du Lieu (Train/Test Split 80/20)\n"
           "> Chia du lieu TRUOC khi tien xu ly de tranh data leakage.\n"
           "> Cac tham so (bounds, imputer, scaler) chi duoc fit tren train set."),
    ("code", r"""
X_all = df.drop(columns=[LABEL])
y_all = df[LABEL].astype(int).values

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
)

print(f'Train: {X_train_raw.shape}  |  Real={np.sum(y_train==0)}, Fake={np.sum(y_train==1)}')
print(f'Test : {X_test_raw.shape}   |  Real={np.sum(y_test==0)},  Fake={np.sum(y_test==1)}')
print(f'Ti le mat can bang train: {np.sum(y_train==0)/np.sum(y_train==1):.2f}:1')
""".strip()),

    # ------------------------------------------------------------------
    # BUOC 2 — IQR Outlier Capping
    # ------------------------------------------------------------------
    ("md", "## Buoc 2 — Xu Ly Ngoai Le (IQR Winsorization)\n"
           "> Bounds chi duoc fit tren train, sau do apply len test."),
    ("code", r"""
def cap_outliers_iqr(X_df, numeric_cols):
    bounds, X_c = {}, X_df.copy()
    for col in numeric_cols:
        s = X_c[col].dropna()
        if len(s) < 4:
            continue
        Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
        IQR = Q3 - Q1
        if IQR == 0:
            continue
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

# Chi cap cac cot so lien tuc (khong cap binary, categorical)
BINARY_COLS = ['profile_pic', 'name_eq_username', 'external_url', 'private']
cap_cols = [c for c in NUM_COLS if c not in BINARY_COLS]

X_train_capped, outlier_bounds = cap_outliers_iqr(X_train_raw, cap_cols)
X_test_capped  = apply_bounds(X_test_raw, outlier_bounds)
print(f'Da fit bounds tren {len(outlier_bounds)} cot')
print(f'Cac cot duoc cap: {list(outlier_bounds.keys())}')
""".strip()),

    # ------------------------------------------------------------------
    # BUOC 3 — Missing Value Imputation
    # ------------------------------------------------------------------
    ("md", "## Buoc 3 — Xu Ly Gia Tri Khuyet (Missing Value Imputation)\n"
           "- **Cot so**: Dien bang **Median** (bao gia tri ngoai le con lai)\n"
           "- **Cot phan loai**: Dien bang **Mode** (gia tri xuat hien nhieu nhat)"),
    ("code", r"""
# Dem missing truoc khi impute
print('Missing TRUOC imputation:')
print(X_train_capped.isnull().sum()[X_train_capped.isnull().sum() > 0].to_string())
""".strip()),
    ("code", r"""
# Impute cot so bang Median
num_imputer = SimpleImputer(strategy='median')
X_train_num = X_train_capped[NUM_COLS].copy()
X_test_num  = X_test_capped[NUM_COLS].copy()

X_train_num_imp = pd.DataFrame(
    num_imputer.fit_transform(X_train_num),
    columns=NUM_COLS, index=X_train_raw.index
)
X_test_num_imp = pd.DataFrame(
    num_imputer.transform(X_test_num),
    columns=NUM_COLS, index=X_test_raw.index
)

# Impute cot phan loai bang Mode
cat_imputer = SimpleImputer(strategy='most_frequent')
if CAT_COLS:
    X_train_cat = X_train_capped[CAT_COLS].copy()
    X_test_cat  = X_test_capped[CAT_COLS].copy()
    X_train_cat_imp = pd.DataFrame(
        cat_imputer.fit_transform(X_train_cat),
        columns=CAT_COLS, index=X_train_raw.index
    )
    X_test_cat_imp = pd.DataFrame(
        cat_imputer.transform(X_test_cat),
        columns=CAT_COLS, index=X_test_raw.index
    )
else:
    X_train_cat_imp = pd.DataFrame(index=X_train_raw.index)
    X_test_cat_imp  = pd.DataFrame(index=X_test_raw.index)

print('Missing SAU imputation (num):', X_train_num_imp.isnull().sum().sum())
print('Missing SAU imputation (cat):', X_train_cat_imp.isnull().sum().sum())
print('Imputer fitted thanh cong!')
""".strip()),

    # ------------------------------------------------------------------
    # BUOC 4 — One-Hot Encoding cho categorical
    # ------------------------------------------------------------------
    ("md", "## Buoc 4 — Ma Hoa Dac Trung Phan Loai (One-Hot Encoding)\n"
           "> Bien doi cac cot text (`account_type`, `platform`) sang dang so nhi phan.\n"
           "> Su dung `drop='first'` de tranh multicollinearity."),
    ("code", r"""
if CAT_COLS:
    ohe = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
    X_train_ohe = ohe.fit_transform(X_train_cat_imp)
    X_test_ohe  = ohe.transform(X_test_cat_imp)
    ohe_names   = ohe.get_feature_names_out(CAT_COLS).tolist()

    X_train_ohe_df = pd.DataFrame(X_train_ohe, columns=ohe_names, index=X_train_raw.index)
    X_test_ohe_df  = pd.DataFrame(X_test_ohe,  columns=ohe_names, index=X_test_raw.index)

    print(f'OHE: {len(CAT_COLS)} cot phan loai -> {len(ohe_names)} cot nhi phan')
    print(f'Cac cot moi: {ohe_names}')
    print()
    print('username_pattern la gi? Phan loai kieu username tu digit_ratio + name==username:')
    print('  word_only    : username toan chu, khong so (sach nhat)')
    print('  word_number  : co ca chu lan so it (0 < ratio <= 0.3)')
    print('  number_heavy : username nhieu so (0.3 < ratio <= 0.7) - co the la bot')
    print('  suspicious   : ratio > 0.7 HOAC name==username - nghi ngo nhat')

    # Hien thi bieu do phan phoi sau OHE
    fig, axes = plt.subplots(1, len(ohe_names), figsize=(4*len(ohe_names), 4))
    if len(ohe_names) == 1:
        axes = [axes]
    palette = ['#06d6a0', '#ef476f', '#ffd166']
    for ax, col in zip(axes, ohe_names):
        vals = X_train_ohe_df[col].value_counts().sort_index()
        ax.bar(vals.index.astype(str), vals.values, color=palette[:len(vals)], edgecolor='white')
        ax.set_title(col, fontsize=9, fontweight='bold')
        ax.set_ylabel('So mau')
    plt.suptitle('Phan Bo Sau One-Hot Encoding (train set)', fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT_DIR / '08b_ohe_dist.png', bbox_inches='tight', dpi=140)
    plt.show()
else:
    ohe_names = []
    X_train_ohe_df = pd.DataFrame(index=X_train_raw.index)
    X_test_ohe_df  = pd.DataFrame(index=X_test_raw.index)
    print('Khong co cot phan loai, bo qua OHE.')
""".strip()),

    # ------------------------------------------------------------------
    # BUOC 5 — log1p FE + StandardScaler
    # ------------------------------------------------------------------
    ("md", "## Buoc 5 — Bien Doi Dac Trung & Chuan Hoa\n"
           "- `log1p` cho 3 cot count co outlier manh\n"
           "- `StandardScaler` cho toan bo cot so"),
    ("code", r"""
COUNT_COLS = [c for c in ['num_posts', 'num_followers', 'num_follows'] if c in NUM_COLS]

df_fe_train = X_train_num_imp.copy()
df_fe_test  = X_test_num_imp.copy()

for col in COUNT_COLS:
    df_fe_train[f'log1p_{col}'] = np.log1p(df_fe_train[col])
    df_fe_test[f'log1p_{col}']  = np.log1p(df_fe_test[col])

# Bo raw count cols, dung log1p thay the
LOG_COLS = [f'log1p_{c}' for c in COUNT_COLS]
KEEP_NUM = [c for c in NUM_COLS if c not in COUNT_COLS] + LOG_COLS

df_fe_train = df_fe_train[KEEP_NUM]
df_fe_test  = df_fe_test[KEEP_NUM]

# Ket hop num + ohe
X_train_combined = pd.concat([df_fe_train, X_train_ohe_df], axis=1)
X_test_combined  = pd.concat([df_fe_test,  X_test_ohe_df],  axis=1)
FINAL_FEATURES = X_train_combined.columns.tolist()

# StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_combined)
X_test_scaled  = scaler.transform(X_test_combined)

print(f'Features cuoi: {len(FINAL_FEATURES)}')
print(FINAL_FEATURES)
print(f'X_train_scaled: {X_train_scaled.shape}')
print(f'X_test_scaled : {X_test_scaled.shape}')
print(f'NaN con lai: train={np.isnan(X_train_scaled).sum()}, test={np.isnan(X_test_scaled).sum()}')
""".strip()),

    ("md", "### Bieu Do Truoc & Sau StandardScaler"),
    ("code", r"""
show_feats = [c for c in ['digit_ratio_username', 'description_length',
               'log1p_num_posts', 'log1p_num_followers', 'log1p_num_follows']
              if c in FINAL_FEATURES]
show_idx = [FINAL_FEATURES.index(f) for f in show_feats]

fig, axes = plt.subplots(2, len(show_idx), figsize=(len(show_idx)*4, 8))
for j, (fidx, fname) in enumerate(zip(show_idx, show_feats)):
    raw = X_train_combined[fname].dropna()
    axes[0, j].hist(raw, bins=40, color='#f77f00', alpha=0.85)
    axes[0, j].set_title(f'{fname}\n(truoc)', fontsize=8)
    axes[1, j].hist(X_train_scaled[:, fidx], bins=40, color='#00b4d8', alpha=0.85)
    axes[1, j].set_title(f'{fname}\n(sau scale)', fontsize=8)
axes[0, 0].set_ylabel('Truoc Scaling')
axes[1, 0].set_ylabel('Sau StandardScaler')
plt.suptitle('Phan Phoi Truoc & Sau Chuan Hoa (Key Features)', fontsize=13)
plt.tight_layout()
plt.savefig(OUT_DIR / '08_before_after_scaling.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    # ------------------------------------------------------------------
    # BUOC 6 — SMOTE
    # ------------------------------------------------------------------
    ("md", "## Buoc 6 — Can Bang Lop Bang SMOTE\n"
           "> SMOTE (Synthetic Minority Over-sampling Technique) sinh mau tong hop cho lop thieu so.\n"
           "> **Chi ap dung tren tap TRAIN** — tap test giu nguyen phan phoi thuc te."),
    ("code", r"""
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'imbalanced-learn', '-q'])
    from imblearn.over_sampling import SMOTE

print('Truoc SMOTE:')
print(f'  Train shape : {X_train_scaled.shape}')
print(f'  Real (0)    : {np.sum(y_train==0)}')
print(f'  Fake (1)    : {np.sum(y_train==1)}')
print(f'  Ti le mat can bang: {np.sum(y_train==0)/np.sum(y_train==1):.2f}:1')
""".strip()),
    ("code", r"""
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

print('Sau SMOTE:')
print(f'  Train shape : {X_train_bal.shape}')
print(f'  Real (0)    : {np.sum(y_train_bal==0)}')
print(f'  Fake (1)    : {np.sum(y_train_bal==1)}')
print(f'  Mau tong hop da sinh: {np.sum(y_train_bal==1) - np.sum(y_train==1)}')
print(f'  Ti le sau SMOTE: {np.sum(y_train_bal==0)/np.sum(y_train_bal==1):.2f}:1')
""".strip()),

    ("md", "### Bieu Do Phan Phoi Lop Truoc & Sau SMOTE"),
    ("code", r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# --- Bar chart truoc vs sau ---
before_counts = [np.sum(y_train==0), np.sum(y_train==1)]
after_counts  = [np.sum(y_train_bal==0), np.sum(y_train_bal==1)]
x = np.arange(2)
w = 0.35
bars_b = axes[0].bar(x - w/2, before_counts, w, label='Truoc SMOTE',
                     color=[COLORS['real'], COLORS['fake']], alpha=0.6, edgecolor='white')
bars_a = axes[0].bar(x + w/2, after_counts, w,  label='Sau SMOTE',
                     color=[COLORS['real'], COLORS['fake']], alpha=1.0, edgecolor='white')
for bar, v in zip(list(bars_b) + list(bars_a), before_counts + after_counts):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                 f'{v:,}', ha='center', fontsize=10, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(['Real (0)', 'Fake (1)'])
axes[0].set_ylabel('So Mau')
axes[0].set_title('So Luong Lop: Truoc vs Sau SMOTE', fontsize=12)
axes[0].legend(fontsize=10)

# --- Pie chart doi chieu ---
before_pct = [c/sum(before_counts)*100 for c in before_counts]
after_pct  = [c/sum(after_counts)*100  for c in after_counts]
axes[1].pie(
    after_counts,
    labels=[f'Real (0)\n{after_counts[0]:,} ({after_pct[0]:.1f}%)',
            f'Fake (1)\n{after_counts[1]:,} ({after_pct[1]:.1f}%)'],
    colors=[COLORS['real'], COLORS['fake']],
    autopct='%1.1f%%', startangle=90, explode=(0.03, 0.03),
    textprops={'color': 'white', 'fontsize': 11},
    wedgeprops={'edgecolor': 'white', 'linewidth': 2}
)
axes[1].set_title('Phan Phoi SAU SMOTE (50/50 Can Bang)', fontsize=12)

plt.suptitle(
    f'SMOTE: {sum(before_counts):,} mau → {sum(after_counts):,} mau  '
    f'(sinh them {np.sum(y_train_bal==1) - np.sum(y_train==1)} mau Fake tong hop)',
    fontsize=13
)
plt.tight_layout()
plt.savefig(OUT_DIR / '09_smote_balance.png', bbox_inches='tight', dpi=140)
plt.show()
""".strip()),

    # ------------------------------------------------------------------
    # Luu cache cho NB 03-05
    # ------------------------------------------------------------------
    ("md", "## Luu Cache Artifacts cho Notebooks 03-05"),
    ("code", r"""
np.save(CACHE_DIR / 'X_train_scaled.npy', X_train_bal)
np.save(CACHE_DIR / 'y_train.npy',         y_train_bal)
np.save(CACHE_DIR / 'X_test_scaled.npy',  X_test_scaled)
np.save(CACHE_DIR / 'y_test.npy',          y_test)
np.save(CACHE_DIR / 'feature_names.npy',  np.array(FINAL_FEATURES, dtype=object))
joblib.dump(scaler,        CACHE_DIR / 'preprocessor.pkl')
joblib.dump(outlier_bounds,CACHE_DIR / 'outlier_bounds.pkl')
joblib.dump(FINAL_FEATURES,CACHE_DIR / 'feature_list.pkl')
X_test_combined.to_pickle(CACHE_DIR / 'X_test_raw.pkl')

print('Saved cache artifacts ->', CACHE_DIR)
print(f'X_train_bal (sau SMOTE): {X_train_bal.shape}')
print(f'X_test_scaled          : {X_test_scaled.shape}')
print(f'Features               : {len(FINAL_FEATURES)}')
""".strip()),

    ("md", "## Tong Ket Quy Trinh Tien Xu Ly\n"
           "| Buoc | Ky Thuat | Ket Qua |\n"
           "|------|----------|---------|\n"
           "| 1 | Train/Test Split 80/20 (stratified) | 4000 train / 1000 test |\n"
           "| 2 | IQR Winsorization (fit tren train) | Kiem soat outlier |\n"
           "| 3 | SimpleImputer: median (num), mode (cat) | 0 NaN con lai |\n"
           "| 4 | One-Hot Encoding (username_pattern) | Binary features |\n"
           "| 5 | log1p + StandardScaler | Features chuan hoa |\n"
           "| 6 | SMOTE (chi tren train) | Train balanced 50/50 |\n\n"
           "=> Tiep theo mo `03_Training.ipynb`."),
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
