# ML_Assignment_N5

Bài tập lớn môn Machine Learning — dự đoán hồ sơ vay mua nhà **bị từ chối**
dựa trên bộ dữ liệu HMDA (Home Mortgage Disclosure Act) 2023, bang Wisconsin.

## Thông tin học phần và nhóm

- **Trường:** Đại học Bách Khoa, ĐHQG-HCM
- **Khoa:** Khoa Khoa học và Kỹ thuật Máy tính
- **Môn học:** Học máy
- **Mã học phần:** CO3117
- **Học kỳ:** HK261 — Học kỳ I, năm học 2026–2027
- **Giảng viên hướng dẫn:** TS. Trương Vĩnh Lân
- **Nhóm:** 5

| STT | Thành viên | MSSV | Email | Phụ trách chính | Tỷ lệ đóng góp |
|---:|---|---:|---|---|---|
| 1 | Nguyễn Kiến Quốc | 2353028 | [quoc.nguyenkien@hcmut.edu.vn](mailto:quoc.nguyenkien@hcmut.edu.vn) | 1. Huấn luyện, tinh chỉnh PCA + Logistic Regression.<br>2. Xây dựng và đánh giá MLP bằng PyTorch.<br>3. Tích hợp `FullPipeline.ipynb`, kiểm thử Colab Run All và tổng hợp so sánh ML–DL.<br>4. Viết phần kết quả, thảo luận và kết luận của báo cáo. | 100% |
| 2 | Trần Thành Trọng | 2353238 | [trong.tran588413799@hcmut.edu.vn](mailto:trong.tran588413799@hcmut.edu.vn) | 1. Xây dựng pipeline tiền xử lý cấu hình được trong `modules/pipeline.py`.<br>2. Hoàn thiện `Pipeline.ipynb`, thử nghiệm các cấu hình imputer, encoder và scaler.<br>3. Huấn luyện, tinh chỉnh và đánh giá Random Forest.<br>4. Quản lý nhánh/PR GitHub và cập nhật cấu trúc, hướng dẫn README. | 100%|
| 3 | Nguyễn Hữu Duy | 2352184 | [duy.nguyen92@hcmut.edu.vn](mailto:duy.nguyen92@hcmut.edu.vn) | 1. Xây dựng bước làm sạch và tạo nhãn trong `modules/preprocessing.py`.<br>2. Hoàn thiện `Preprocessing.ipynb`, kiểm tra kết quả làm sạch.<br>3. Huấn luyện, tinh chỉnh và đánh giá Logistic Regression cơ bản.<br>4. Viết phần dữ liệu, tiền xử lý và Logistic Regression trong báo cáo. | 100% |
| 4 | Lê Trần Minh Đức | 2352265 | [duc.letranminh@hcmut.edu.vn](mailto:duc.letranminh@hcmut.edu.vn) | 1. Phát triển phần EDA và `EDA.ipynb` (tách thành `modules/eda.py` nếu cần).<br>2. Kiểm tra nguồn dữ liệu, chất lượng dữ liệu và tạo biểu đồ EDA.<br>3. Huấn luyện, tinh chỉnh và đánh giá HistGradientBoosting.<br>4. Chuẩn bị hình, bảng và nhận xét EDA/mô hình để đưa vào báo cáo. | 100% |


## Mục tiêu và câu hỏi nghiên cứu

Dự án xây dựng pipeline học máy cho dữ liệu dạng bảng HMDA năm 2023 tại bang Wisconsin, nhằm phân loại hồ sơ vay mua nhà bị từ chối (`denied = 1`) với action_taken=3. Đây là bài tập học thuật, không dùng để đưa ra quyết định cho vay thực tế.

Các mục tiêu chính:

1. Khám phá chất lượng, phân phối, giá trị thiếu và đặc điểm của dữ liệu bằng EDA.
2. Xây dựng pipeline tiền xử lý có thể cấu hình, xử lý missing values và biến phân loại, đồng thời hạn chế rò rỉ dữ liệu.
3. Trích xuất đặc trưng và so sánh các mô hình học máy truyền thống, gồm Logistic Regression, PCA + Logistic Regression, Random Forest và HistGradientBoosting.
4. Đánh giá mô hình phù hợp với bài toán phân lớp lệch, đặc biệt qua PR-AUC, cùng precision, recall và F1-score.
5. Mở rộng bằng MLP dùng PyTorch và so sánh với các mô hình truyền thống trên cùng phép chia train/test.

Các câu hỏi nghiên cứu:

1. Cấu hình/mô hình học máy truyền thống nào đạt PR-AUC tốt nhất trong quá trình validation?
2. Các lựa chọn tiền xử lý và biểu diễn đặc trưng tác động thế nào đến hiệu quả mô hình?
3. MLP có cải thiện kết quả so với các mô hình truyền thống trên bài toán này không?

## Cấu trúc thư mục

```
.
├── notebooks/
│   ├── EDA.ipynb              # Bước 1: Phân tích dữ liệu khám phá (EDA)
│   ├── Preprocessing.ipynb    # Bước 2: Tiền xử lý cơ bản
│   ├── Pipeline.ipynb         # Bước 3: Pipeline tiền xử lý nâng cao (missing, encoder, scaler)
│   ├── Modeling.ipynb         # Bước 4: PCA, Logistic, Random Forest và Gradient Boosting
│   ├── DeepLearning.ipynb     # Mở rộng: PyTorch MLP và so sánh với ML truyền thống
│   └── FullPipeline.ipynb     # Chạy toàn bộ quy trình từ EDA đến Deep Learning bằng Run all
├── modules/
│   ├── data.py                # Tải dữ liệu HMDA về data/ (tự động khi chạy notebook)
│   ├── preprocessing.py       # Tiền xử lý cơ bản: định dạng, loại cột thừa, tạo nhãn
│   ├── pipeline.py            # build_preprocessor(cfg): imputer / encoder / scaler cấu hình được
│   ├── modeling.py            # GridSearchCV, PCA, Random Forest, Gradient Boosting và lưu artifacts
│   └── deep_learning.py       # TabularMLP (PyTorch), Early Stopping và so sánh DL vs ML
├── data/                      # Dữ liệu gốc + dữ liệu đã làm sạch (bị .gitignore)
├── features/                  # Đặc trưng đã trích xuất
├── reports/                   # Biểu đồ / báo cáo
└── requirements.txt           # Thư viện cần khi chạy trên máy
```

## Dữ liệu

- **Nguồn:** HMDA Data Browser API (FFIEC/CFPB), lọc theo bang Wisconsin, năm 2023,
  vay mua nhà, kết quả hồ sơ 1/2/3:
  <https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=WI&years=2023&actions_taken=1,2,3&loan_purposes=1>
- **File:** `actions_taken_1-2-3_loan_purposes_1_state_WI.csv` — 68.491 dòng × 99 cột.
  Khi chạy notebook, `modules/data.py` tự tải file này về `data/` nếu chưa có.
- **Nhãn:** `denied = 1` nếu `action_taken = 3` (bị từ chối); `denied = 0` nếu
  `action_taken` là 1 (giải ngân) hoặc 2 (được duyệt nhưng không nhận).
  Cột `action_taken` bị bỏ sau khi tạo nhãn để tránh rò rỉ nhãn.
- **Phân bố nhãn sau tiền xử lý:** 6.131 bị từ chối / 62.319 được duyệt (lớp dương ≈ 9%).

## Tiến độ

- [x] **Bước 1 — EDA cơ bản** (`notebooks/EDA.ipynb`): thống kê mô tả, missing values,
      ngoại lai, phân phối biến phân loại, ma trận tương quan.
- [x] **Bước 2 — Tiền xử lý cơ bản** (`notebooks/Preprocessing.ipynb`, `modules/preprocessing.py`):
  - Định dạng dữ liệu: chuẩn hoá tên cột; xử lý mã đặc biệt `Exempt`, `1111`,
    `8888`, `9999`; ép kiểu số cho các cột số đang lưu dạng chuỗi; quy đổi cột
    dạng khoảng (debt-to-income, số căn hộ) về giá trị số.
  - Loại bỏ 63 cột thừa: cột định danh/địa lý; cột rò rỉ dữ liệu (lý do từ chối,
    lãi suất và chi phí khi giải ngân, `hoepa_status`, `purchaser_type`,
    `initially_payable_to_institution`); thuộc tính nhân khẩu được bảo vệ (chủng tộc,
    dân tộc, giới tính, tuổi); cột hằng số; cột thiếu trên 90%.
  - Loại 41 dòng trùng lặp; tạo nhãn `denied`.
  - Kết quả: **99 → 36 cột** (35 đặc trưng + nhãn), tỷ lệ thiếu trung bình
    **29,41% → 5,67%**.
- [x] **Bước 3a — Pipeline tiền xử lý nâng cao** (`notebooks/Pipeline.ipynb`, `modules/pipeline.py`):
  - Chia train/test 80/20 phân tầng (`random_state=42`); tập test để dành cho đánh giá cuối.
  - Phân nhóm cột: 13 biến số, 4 biến suy ra (`loan_to_income`, `has_intro_rate`,
    `is_exempt`, `has_coapplicant`), 17 biến phân loại (gồm các mã số nguyên của HMDA).
  - Làm sạch bổ sung: số 0 ở các cột tract là mã thiếu → NaN; clip `loan_to_value_ratio`;
    `log1p` cho các biến lệch nặng.
  - `build_preprocessor(cfg)` cấu hình được: imputer số (`mean` / `median` / `knn` /
    `iterative`, có/không missing indicator), imputer phân loại (`constant` / `most_frequent`),
    encoder (`onehot` / `ordinal`), scaler (`none` / `standard` / `minmax` có `feature_range` /
    `robust`). Đặt trong sklearn `Pipeline` nên chỉ fit trên train.
  - Kiểm tra nhanh bằng Logistic Regression (3-fold CV trên train): PR-AUC ≈ 0,45 so với
    mức ngẫu nhiên ≈ 0,09.
- [x] **Bước 3b — PCA và GridSearchCV**: PCA + Logistic Regression trong `Modeling.ipynb`.
- [x] **Bước 4 — Huấn luyện & đánh giá mô hình**: Logistic, PCA + Logistic, Random Forest
      và HistGradientBoosting; metrics test cho lớp `denied = 1` (precision, recall, F1, PR-AUC).
- [x] **Phần mở rộng — Deep Learning (`notebooks/DeepLearning.ipynb`)**: PyTorch MLP
      (`BatchNorm1d`, `Dropout`, `BCEWithLogitsLoss(pos_weight)`), so sánh trực tiếp với pipeline ML truyền thống.

## Cách chạy

Các notebook nằm trong `notebooks/`. Ô code đầu tiên của mỗi notebook chuẩn bị môi trường:
trên Colab thì tự clone repo, trên máy thì chuyển thư mục làm việc về gốc repo. Dữ liệu được
tải tự động về `data/` nếu chưa có.

**Trên Google Colab:** để chạy toàn bộ quy trình trong một lần, mở
`notebooks/FullPipeline.ipynb` từ GitHub rồi chọn Runtime → Run all. Notebook tự clone
branch `main`, cài dependencies và tải dữ liệu HMDA nếu chưa có. Có thể bật GPU trong
Runtime → Change runtime type để tăng tốc phần Deep Learning.

**Tại máy:**

```bash
python -m venv .venv
# Windows:            .venv\Scripts\activate
# Linux/macOS (bash): source .venv/bin/activate
# fish:               source .venv/bin/activate.fish
pip install -r requirements.txt
jupyter notebook notebooks/Preprocessing.ipynb
```

Hoặc dùng trực tiếp module trong code:

```python
from modules.data import tai_du_lieu
from modules.preprocessing import tien_xu_ly_du_lieu, luu_du_lieu_sach
from modules.pipeline import chia_train_test, build_preprocessor

df_sach, bao_cao = tien_xu_ly_du_lieu(tai_du_lieu())
luu_du_lieu_sach(df_sach, "data/cleaned_hmda.csv")

X_train, X_test, y_train, y_test = chia_train_test(df_sach)
pre = build_preprocessor({"imputer_num": "median", "scaler": "minmax", "minmax_range": (-1, 1)})
Xt_train = pre.fit_transform(X_train)   # chỉ fit trên train
Xt_test = pre.transform(X_test)
```

## Báo cáo và liên kết

- **Notebook Colab:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Q4105/ML_Assignment_N5/blob/main/notebooks/FullPipeline.ipynb)
- **GitHub:** [Q4105/ML_Assignment_N5](https://github.com/Q4105/ML_Assignment_N5)

