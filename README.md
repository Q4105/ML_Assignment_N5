# ML_Assignment_N5

Bài tập lớn môn Machine Learning — dự đoán khả năng được duyệt khoản vay
dựa trên bộ dữ liệu HMDA (Home Mortgage Disclosure Act) 2023, bang Wisconsin.

## Cấu trúc thư mục

```
.
├── EDA.ipynb                  # Bước 1: Phân tích dữ liệu khám phá (EDA)
├── Preprocessing.ipynb        # Bước 2: Tiền xử lý cơ bản
├── modules/
│   └── preprocessing.py       # Hàm tiền xử lý dùng lại được (import vào pipeline)
├── data/                      # Dữ liệu gốc + dữ liệu đã làm sạch (bị .gitignore)
├── features/                  # Đặc trưng đã trích xuất
├── notebooks/                 # Notebook thử nghiệm
└── reports/                   # Biểu đồ / báo cáo
```

## Dữ liệu

`actions_taken_1-2-3_loan_purposes_1_state_WI.csv` — 68.491 dòng × 99 cột.
Cột mục tiêu: `action_taken` (1 = giải ngân, 2 = được duyệt nhưng không nhận, 3 = bị từ chối).

## Tiến độ

- [x] **Bước 1 — EDA cơ bản** (`EDA.ipynb`): thống kê mô tả, missing values,
      ngoại lai, phân phối biến phân loại, ma trận tương quan.
- [x] **Bước 2 — Tiền xử lý cơ bản** (`Preprocessing.ipynb`):
  - Định dạng dữ liệu: chuẩn hoá tên cột; xử lý mã đặc biệt `Exempt`, `1111`,
    `8888`, `9999`; ép kiểu số cho cột tiền tệ/lãi suất; quy đổi cột dạng khoảng
    (tuổi, debt-to-income, số căn hộ) về giá trị số.
  - Loại bỏ cột thừa: cột hằng số, cột định danh/địa lý, cột rò rỉ dữ liệu
    (`denial_reason-*`) và cột thiếu trên 90%.
  - Kết quả: **99 → 66 cột**, tỷ lệ thiếu trung bình **29,41% → 8,43%**.
- [ ] **Bước 3 — Feature Engineering**: mã hoá biến phân loại, xử lý missing
      values còn lại, chuẩn hoá dữ liệu, xử lý mất cân bằng lớp.
- [ ] **Bước 4 — Huấn luyện & đánh giá mô hình**.

## Cách chạy

Notebook tự dò đường dẫn file CSV trong `sample_data/`, `data/` hoặc thư mục hiện tại,
nên chạy được cả trên Google Colab lẫn tại máy.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scikit-learn matplotlib seaborn
```

Hoặc dùng trực tiếp module trong code:

```python
from modules.preprocessing import tien_xu_ly_du_lieu, luu_du_lieu_sach

df_sach, bao_cao = tien_xu_ly_du_lieu("data/actions_taken_1-2-3_loan_purposes_1_state_WI.csv")
luu_du_lieu_sach(df_sach, "data/cleaned_hmda.csv")
```
