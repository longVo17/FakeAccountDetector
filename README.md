# Instagram Fake Account Detection

Phát hiện tài khoản Instagram giả mạo bằng 6 thuật toán Machine Learning **viết
from-scratch (NumPy)**: Logistic Regression, KNN, Gaussian Naive Bayes, Decision
Tree (CART), Random Forest và Linear SVM.

Pipeline 18 bước bám sát kế hoạch trong `implementation_plan_14h.md`:

1. Load & chuẩn hoá tên cột
2. Class distribution + Missing values (2 biểu đồ)
3. EDA — Histogram, Boxplot, Correlation (3 biểu đồ)
4. PCA 2D + DBSCAN/KMeans (2 biểu đồ)
5. Feature Engineering — `log1p` cho count features
6. Train/Test split 80/20 stratified
7. IQR Winsorization (chỉ fit trên train)
8. SimpleImputer + StandardScaler + cache (2 biểu đồ)
9-11. Train + predict 6 models from scratch
12. Bảng so sánh metrics
13. Dashboard 4 panel
14. Classification report + Confusion matrix top 3
15. ROC curves
16. PR curves + Feature importance (2 biểu đồ cuối)
17. Hyperparameter tuning Random Forest (Grid Search + 5-Fold CV)
18. Lưu model + Inference end-to-end + Tổng kết

## Cấu trúc dự án

```
FinalML/
├── datashet/
│   └── instagram.csv               # 5.000 mẫu, 12 cột, balanced 50/50
├── models/                         # 6 thuật toán from-scratch
│   ├── logistic_regression.py
│   ├── knn.py
│   ├── naive_bayes.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   └── svm.py
├── notebooks/                      # 5 notebook chia theo giai đoạn
├── web/
│   ├── predict_api.py              # FastAPI inference service
│   └── index.html                  # Giao diện single-page
├── cache/                          # Sinh ra khi chạy pipeline
├── outputs/                        # 14 biểu đồ PNG
├── saved_models/                   # best_model.pkl, preprocessor.pkl, ...
├── build_notebooks.py
├── run_pipeline_instagram.py
├── requirements.txt
└── README.md
```

## Cài đặt

```bash
python -m pip install -r requirements.txt
```

## Chạy toàn bộ pipeline

```bash
python run_pipeline_instagram.py
```

Sau khi chạy xong:

- 14 biểu đồ nằm trong `outputs/`
- Các artifact cache nằm trong `cache/`
- Model + preprocessor + outlier bounds + feature list nằm trong `saved_models/`

## Sinh notebook (tuỳ chọn)

```bash
python build_notebooks.py
```

Lệnh trên tạo 5 notebook trong `notebooks/`:

1. `01_EDA.ipynb`
2. `02_Preprocessing.ipynb`
3. `03_Training.ipynb`
4. `04_Evaluation.ipynb`
5. `05_Optimization.ipynb`

## Demo Web

```bash
uvicorn web.predict_api:app --reload --port 8000
# mở web/index.html bằng trình duyệt hoặc truy cập http://localhost:8000
```

Trang web cho phép nhập đặc trưng profile Instagram → trả về dự đoán
Real/Fake kèm xác suất.

## Đặc trưng đầu vào (11 features sau Feature Engineering)

| Tên cột                | Ý nghĩa                                |
|------------------------|----------------------------------------|
| `profile_pic`          | Có ảnh đại diện hay không (0/1)        |
| `digit_ratio_username` | Tỷ lệ chữ số trong username            |
| `fullname_words`       | Số từ trong fullname                   |
| `digit_ratio_fullname` | Tỷ lệ chữ số trong fullname            |
| `name_eq_username`     | Fullname trùng username (0/1)          |
| `description_length`   | Độ dài bio/description                 |
| `external_url`         | Có URL ngoài hay không (0/1)           |
| `private`              | Tài khoản private (0/1)                |
| `log1p_num_posts`      | `log1p(#posts)`                        |
| `log1p_num_followers`  | `log1p(#followers)`                    |
| `log1p_num_follows`    | `log1p(#follows)`                      |

## Ghi chú kỹ thuật

- **Dataset đã cân bằng 50/50** ⇒ không dùng SMOTE.
- **Tất cả feature là số** ⇒ không dùng OneHotEncoder.
- **Outlier mạnh** ở `num_posts`, `num_followers`, `num_follows` ⇒ `log1p`
  trước rồi mới IQR capping.
- **IQR bounds** chỉ được fit trên train ⇒ tránh data leakage.
- **6 mô hình from-scratch**: sklearn chỉ dùng cho PCA, DBSCAN, KMeans,
  StandardScaler, SimpleImputer, ColumnTransformer, Pipeline,
  `train_test_split`, `KFold` và các metric.
