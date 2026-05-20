# Instagram Fake Account Detection

Dự án phát hiện tài khoản Instagram giả mạo, sử dụng 6 thuật toán Machine Learning **viết from-scratch (NumPy)**: Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree (CART), Random Forest và Linear SVM.

Dự án này mô phỏng quy trình xử lý dữ liệu thô trong thực tế (mất cân bằng nhãn, thiếu dữ liệu, biến phân loại) và áp dụng các kỹ thuật tiền xử lý tương ứng trước khi huấn luyện mô hình.

## Cấu trúc dự án

```
FinalML/
├── datashet/
│   ├── instagram.csv               # Dataset gốc đã qua làm sạch
│   └── instagram_raw.csv           # Dataset thô mô phỏng thực tế (imbalanced, missing, categorical)
├── generate_raw_dataset.py         # Script tạo instagram_raw.csv từ instagram.csv
├── models/                         # 6 thuật toán từ đầu bằng NumPy
│   ├── logistic_regression.py
│   ├── knn.py
│   ├── naive_bayes.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   └── svm.py
├── notebooks/                      # 5 notebook chia theo giai đoạn
│   ├── 01_EDA.ipynb                # Khám phá dữ liệu thô (missing, phân bố lớp)
│   ├── 02_Preprocessing.ipynb      # Tiền xử lý (Imputer, OHE, SMOTE, Scaler)
│   ├── 03_Training.ipynb           # Huấn luyện 6 mô hình
│   ├── 04_Evaluation.ipynb         # Đánh giá (Confusion Matrix, ROC, PR)
│   └── 05_Optimization.ipynb       # Tối ưu hoá siêu tham số
├── web/
│   ├── app_instagram.py            # Flask API/Web UI để dự đoán
├── cache/                          # Sinh ra khi chạy pipeline
├── outputs/                        # Biểu đồ và hình ảnh phân tích
├── saved_models/                   # Models đã train và transformers (preprocessor.pkl, ...)
├── build_notebooks.py              # Script sinh ra 5 notebooks
├── run_pipeline_instagram.py       # Script chạy toàn bộ quy trình E2E
├── requirements.txt
└── README.md
```

## Các Vấn Đề Dữ Liệu Thực Tế Được Xử Lý

Pipeline được thiết kế để xử lý dữ liệu `instagram_raw.csv` với các vấn đề thực tế sau:

1. **Mất cân bằng nhãn (Class Imbalance):** 
   - Tỷ lệ Real ~65%, Fake ~35%.
   - **Giải pháp:** Sử dụng **SMOTE** (Synthetic Minority Over-sampling Technique) chỉ trên tập Train để cân bằng 50/50 trước khi đưa vào mô hình.
2. **Dữ liệu bị thiếu (Missing Values):**
   - Giả lập ~3.850 giá trị NaN rải rác trên 7 cột số.
   - **Giải pháp:** Xử lý bằng `SimpleImputer` (median cho cột số).
3. **Biến phân loại (Categorical Features):**
   - Derive ra cột `username_pattern` từ dữ liệu số (`word_only`, `word_number`, `number_heavy`, `suspicious`) để mô tả thói quen đặt tên.
   - **Giải pháp:** Sử dụng **One-Hot Encoding (OHE)** để mã hoá thành dạng nhị phân trước khi Scale.

## Hướng dẫn chạy và triển khai (Triển khai Local/Máy tính cá nhân)

### 1. Cài đặt môi trường

Đảm bảo bạn đã cài đặt Python 3.8 trở lên. Chạy lệnh sau để cài các thư viện cần thiết:

```bash
python -m pip install -r requirements.txt
# Nếu bạn chưa có thư viện SMOTE (imbalanced-learn), cài thêm bằng:
pip install imbalanced-learn
```

### 2. Sinh Dataset Thô (Tùy chọn)

Dataset `datashet/instagram_raw.csv` đã có sẵn. Nếu bạn muốn sinh lại từ data gốc:

```bash
python generate_raw_dataset.py
```

### 3. Tạo các Notebooks

Khởi tạo hoặc cập nhật 5 file Jupyter Notebooks từ mã nguồn:

```bash
python build_notebooks.py
```
Sau đó bạn có thể mở các notebook trong thư mục `notebooks/` bằng Jupyter Lab hoặc VS Code để xem chi tiết quá trình EDA và Preprocessing.

### 4. Chạy toàn bộ Pipeline (End-to-End)

Chạy pipeline E2E từ tiền xử lý, huấn luyện, đến xuất mô hình và vẽ biểu đồ.

```bash
python run_pipeline_instagram.py
```
Sau khi chạy xong:
- Các biểu đồ phân tích sẽ nằm trong thư mục `outputs/`
- Data đã chuẩn hoá được lưu vào `cache/`
- Mô hình random forest tốt nhất và preprocessor nằm trong `saved_models/`

### 5. Khởi động Giao diện Web (Inference)

Chạy ứng dụng web bằng Flask để thử nghiệm mô hình đã train:

```bash
python app_instagram.py
```
- Truy cập vào **http://localhost:5000** trên trình duyệt của bạn.
- Điền các thông số của một account Instagram vào form, hệ thống sẽ dự đoán đây là tài khoản Thật hay Giả, kèm theo độ tin cậy (Probability).
