# ML_Assignment_N5

Bài tập lớn môn Machine Learning — dự đoán hồ sơ vay mua nhà **bị từ chối**
dựa trên bộ dữ liệu HMDA (Home Mortgage Disclosure Act) 2023, bang Wisconsin.

## Cấu trúc thư mục

```
.
├── notebooks/
│   ├── EDA.ipynb              # Bước 1: Phân tích dữ liệu khám phá (EDA)
│   └── Preprocessing.ipynb    # Bước 2: Tiền xử lý cơ bản
├── modules/
│   └── preprocessing.py       # Hàm tiền xử lý dùng lại được (import vào pipeline)
├── data/                      # Dữ liệu gốc + dữ liệu đã làm sạch (bị .gitignore)
├── features/                  # Đặc trưng đã trích xuất
└── reports/                   # Biểu đồ / báo cáo
```

## Dữ liệu

- **Nguồn:** HMDA Data Browser API (FFIEC/CFPB), lọc theo bang Wisconsin, năm 2023,
  vay mua nhà, kết quả hồ sơ 1/2/3:
  <https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=WI&years=2023&actions_taken=1,2,3&loan_purposes=1>
- **File:** `actions_taken_1-2-3_loan_purposes_1_state_WI.csv` — 68.491 dòng × 99 cột,
  đặt trong `data/`.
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
- [ ] **Bước 3 — Feature Engineering**: mã hoá biến phân loại, xử lý missing
      values còn lại, chuẩn hoá dữ liệu, xử lý mất cân bằng lớp.
- [ ] **Bước 4 — Huấn luyện & đánh giá mô hình**: chỉ số chính tính trên lớp
      `denied = 1` (precision, recall, F1, PR-AUC).

## Cách chạy

Các notebook nằm trong `notebooks/`. Ô code đầu tiên của mỗi notebook tự đưa thư mục làm việc
về **gốc repo** (nơi có `modules/` và `data/`), nên mọi đường dẫn trong notebook tính từ gốc repo.
Đặt file CSV vào `data/` trước khi chạy.

**Tại máy:**

```bash
python -m venv .venv
# Windows:            .venv\Scripts\activate
# Linux/macOS (bash): source .venv/bin/activate
# fish:               source .venv/bin/activate.fish
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook notebooks/Preprocessing.ipynb
```

**Trên Google Colab:** clone repo, `%cd` vào thư mục repo, tải file CSV vào `data/`
(có thể dùng `wget` với link API ở mục Dữ liệu), rồi chạy notebook.

Hoặc dùng trực tiếp module trong code:

```python
from modules.preprocessing import tien_xu_ly_du_lieu, luu_du_lieu_sach

df_sach, bao_cao = tien_xu_ly_du_lieu("data/actions_taken_1-2-3_loan_purposes_1_state_WI.csv")
luu_du_lieu_sach(df_sach, "data/cleaned_hmda.csv")
```
