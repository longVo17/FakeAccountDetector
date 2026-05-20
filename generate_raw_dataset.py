"""
generate_raw_dataset.py
=======================
Tao file datashet/instagram_raw.csv tu instagram.csv goc, voi 3 thay doi co y:

    1. MAT CAN BANG NHAN  — chinh lai phan bo fake thanh ~35% thay vi 50%
       => can dung SMOTE de can bang truoc khi train

    2. COT PHAN LOAI       — them cot `account_type` (3 gia tri: Personal/Business/Creator)
       va `platform`       (3 gia tri: Instagram/Facebook/TikTok)
       => can dung One-Hot Encoding

    3. GIA TRI KHUYET      — chen NaN ngau nhien vao 7 cot so
       (khoang 7-13% moi cot, tong ~5700 NaN)
       => can dung Imputer

Tat ca feature goc duoc giu nguyen, khong them feature moi tinh toan.
Chi lam 3 thay doi tren la du de minh hoa day du quy trinh tien xu ly.

Chay:
    python generate_raw_dataset.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng  = np.random.default_rng(SEED)

ROOT     = Path(__file__).resolve().parent
SRC_CSV  = ROOT / 'datashet' / 'instagram.csv'
DST_CSV  = ROOT / 'datashet' / 'instagram_raw.csv'

# ------------------------------------------------------------------ #
# 1. Doc data goc
# ------------------------------------------------------------------ #
print("[1] Doc instagram.csv goc ...")
df = pd.read_csv(SRC_CSV)
print(f"    Shape goc : {df.shape}")
print(f"    Columns   : {df.columns.tolist()}")
print(f"    Label dist: {df['fake'].value_counts().to_dict()}")

# Chuyen doi kieu du lieu cho an toan
df = df.copy()

# ------------------------------------------------------------------ #
# 2. MAT CAN BANG NHAN: chinh fake tu 50% xuong ~35%
#    Giu nguyen tat ca 2500 mau Real (fake=0).
#    Lay ngau nhien 1667 mau tu 2500 mau Fake (fake=1) => 1667/5167 ~= 32%
#    Nhung de khop dung 5000 dong, ta lay real=3333 + fake=1667 (ty le 2:1 ~33%)
# ------------------------------------------------------------------ #
print("\n[2] Dieu chinh phan bo nhan (mat can bang) ...")

idx_real = df[df['fake'] == 0].index.tolist()  # 2500 mau
idx_fake = df[df['fake'] == 1].index.tolist()  # 2500 mau

# Muon: Real=3241, Fake=1759 => Real=64.8%, Fake=35.2%
# => them 741 mau Real tu cach oversample nhe (lay lai tu idx_real)
N_REAL_EXTRA = 741   # real them
N_REAL = len(idx_real)                         # 2500
N_FAKE_KEEP = 1759                             # giu lai

# Lay ngau nhien fake
chosen_fake = rng.choice(idx_fake, size=N_FAKE_KEEP, replace=False).tolist()

# Them real bang cach lay lai (dup) mot so dong real — shuffle de khong trung nhau nhieu
extra_real = rng.choice(idx_real, size=N_REAL_EXTRA, replace=True).tolist()

all_idx = idx_real + extra_real + chosen_fake
rng.shuffle(all_idx)

df_new = df.loc[all_idx].reset_index(drop=True)
print(f"    Shape moi : {df_new.shape}")
print(f"    Real (0)  : {(df_new['fake']==0).sum()} ({(df_new['fake']==0).mean()*100:.1f}%)")
print(f"    Fake (1)  : {(df_new['fake']==1).sum()} ({(df_new['fake']==1).mean()*100:.1f}%)")

# ------------------------------------------------------------------ #
# 3. COT PHAN LOAI: them `username_pattern`
#
#    Derive TRUC TIEP tu cac cot so da co:
#      - nums/length username (sau rename: digit_ratio_username)
#      - name==username
#      - fullname words
#
#    4 gia tri (ordered tu "sach" den "nghi ngo"):
#      "word_only"    : username toan chu cai (digit_ratio = 0)
#      "word_number"  : username co chu & so nhe (0 < ratio <= 0.3)
#      "number_heavy" : username nhieu so (0.3 < ratio <= 0.7) - dau hieu bot nhe
#      "suspicious"   : ratio > 0.7 HOAC name==username - dau hieu bot ro
#
#    Day la bien doi hop le vi:
#      - Khong tao them thong tin moi, chi DOI DANG tu so sang category
#      - Co y nghia phan loai thuc te doi voi fake detection
#      - Fake accounts co xu huong "number_heavy" va "suspicious" cao hon
# ------------------------------------------------------------------ #
print("\n[3] Them cot phan loai: username_pattern (derive tu digit_ratio + name==username) ...")

# Lay cac cot can thiet (ten goc trong file)
digit_ratio  = df_new['nums/length username']
name_eq_user = df_new['name==username']

def classify_username(ratio, eq):
    """Phan loai kieu username theo digit ratio va name==username."""
    if eq == 1 or ratio > 0.7:
        return 'suspicious'      # name trung username HOAC > 70% la so
    elif ratio > 0.3:
        return 'number_heavy'    # nhieu so (0.3 - 0.7)
    elif ratio > 0.0:
        return 'word_number'     # co ca chu lan so (< 30% so)
    else:
        return 'word_only'       # toan chu cai, khong co so

username_pattern_vals = [
    classify_username(r, e)
    for r, e in zip(digit_ratio.fillna(0), name_eq_user.fillna(0))
]

df_new.insert(len(df_new.columns) - 1, 'username_pattern', username_pattern_vals)

vc = pd.Series(username_pattern_vals).value_counts()
print(f"    Phan bo username_pattern:")
for cat, cnt in vc.items():
    print(f"      {cat:15s}: {cnt:5d} ({cnt/len(df_new)*100:.1f}%)")

# Xac nhan: fake accounts co xu huong 'suspicious'/'number_heavy' cao hon
print("\n    Phan bo theo nhan (fake vs real):")
tmp = pd.DataFrame({'pat': username_pattern_vals, 'fake': df_new['fake'].values})
print(tmp.groupby(['pat', 'fake']).size().unstack(fill_value=0))

# ------------------------------------------------------------------ #
# 4. GIA TRI KHUYET: chen NaN vao 7 cot so
#    Cac cot binary (0/1) va ty le (0-1) khong nen them NaN vi kho logic.
#    Tap trung vao: #posts, #followers, #follows,
#                   description length, nums/length username,
#                   fullname words, nums/length fullname
#
#    Phan bo MCAR (Missing Completely At Random)
# ------------------------------------------------------------------ #
print("\n[4] Chen gia tri khuyet (MCAR) ...")

# (cot, ty le NaN)
missing_plan = [
    ('#posts',                0.12),
    ('#followers',            0.13),
    ('#follows',              0.12),
    ('description length',    0.11),
    ('nums/length username',  0.10),
    ('fullname words',        0.10),
    ('nums/length fullname',  0.09),
]

total_nan = 0
for col, rate in missing_plan:
    n_missing = int(len(df_new) * rate)
    miss_idx  = rng.choice(len(df_new), size=n_missing, replace=False)
    df_new.loc[miss_idx, col] = np.nan
    total_nan += n_missing
    print(f"    {col:30s}: {n_missing} NaN ({rate*100:.0f}%)")

print(f"\n    Tong NaN : {df_new.isnull().sum().sum()} (ke hoach: ~{total_nan})")
print(f"    Cot co NaN: {(df_new.isnull().sum() > 0).sum()}")

# ------------------------------------------------------------------ #
# 5. Kiem tra ket qua cuoi
# ------------------------------------------------------------------ #
print("\n[5] Ket qua cuoi ...")
print(f"    Shape      : {df_new.shape}")
print(f"    Columns    : {df_new.columns.tolist()}")
print(f"    Dtypes:\n{df_new.dtypes}")
print(f"\n    Missing per col:")
miss_summary = df_new.isnull().sum()
print(miss_summary[miss_summary > 0])
print(f"\n    Label:\n{df_new['fake'].value_counts()}")

# ------------------------------------------------------------------ #
# 6. Luu file
# ------------------------------------------------------------------ #
df_new.to_csv(DST_CSV, index=False)
print(f"\n[6] Da luu: {DST_CSV}")
print(f"    Size: {DST_CSV.stat().st_size / 1024:.1f} KB")
print("\nDone!")
