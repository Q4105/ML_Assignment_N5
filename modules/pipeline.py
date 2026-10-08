"""
modules/pipeline.py
===================
Pipeline tiền xử lý nâng cao (Missing values, Encoders, Scalers) cho dữ liệu HMDA
Wisconsin 2023. Chạy **sau** bước tiền xử lý cơ bản ``modules/preprocessing.py``.

Luồng dữ liệu::

    CSV gốc --tien_xu_ly_du_lieu()--> df_sach (35 đặc trưng + nhãn ``denied``)
            --chia_train_test()-----> X_train, X_test, y_train, y_test
            --build_preprocessor(cfg).fit(X_train)--> ma trận số cho mô hình

Mọi bước có học tham số (imputer, encoder, scaler) nằm trong sklearn ``Pipeline``,
nên chỉ được fit trên tập train (không rò rỉ thông tin từ tập test).

Ví dụ:

    >>> from modules.preprocessing import tien_xu_ly_du_lieu
    >>> from modules.pipeline import chia_train_test, build_preprocessor
    >>> df_sach, _ = tien_xu_ly_du_lieu("data/actions_taken_1-2-3_loan_purposes_1_state_WI.csv")
    >>> X_train, X_test, y_train, y_test = chia_train_test(df_sach)
    >>> pre = build_preprocessor({"imputer_num": "median", "scaler": "minmax", "minmax_range": (-1, 1)})
    >>> Xt_train = pre.fit_transform(X_train)
    >>> Xt_test = pre.transform(X_test)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (bật IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from modules.preprocessing import COT_RO_RI, TIEN_TO_BAO_VE

# --------------------------------------------------------------------------------------
# NHÓM CỘT (tên cột sau khi đã chuẩn hoá bởi modules/preprocessing.py)
# --------------------------------------------------------------------------------------

#: Nhãn: 1 = bị từ chối, 0 = được duyệt.
COT_NHAN = "denied"

#: Biến số gốc (kể cả DTI và total_units đã được quy đổi về số ở bước cơ bản).
COT_SO_GOC = [
    "loan_amount", "income", "property_value", "loan_to_value_ratio", "loan_term",
    "debt_to_income_ratio", "total_units",
    "tract_population", "ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage",
    "tract_owner_occupied_units", "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units",
]

#: Đặc trưng suy ra, do ``LamSachBoSung`` tạo thêm (xử lý như biến số).
COT_SUY_RA = ["loan_to_income", "has_intro_rate", "is_exempt", "has_coapplicant"]

#: Biến phân loại. Nhiều cột là mã số nguyên của HMDA (loan_type = 1..4, ...): phải
#: coi là phân loại, KHÔNG được scale như số.
COT_PHAN_LOAI = [
    "conforming_loan_limit", "preapproval", "loan_type", "lien_status",
    "open_end_line_of_credit", "business_or_commercial_purpose",
    "interest_only_payment", "balloon_payment", "other_nonamortizing_features",
    "construction_method", "occupancy_type",
    "manufactured_home_secured_property_type", "manufactured_home_land_property_interest",
    "applicant_credit_score_type", "co_applicant_credit_score_type",
    "submission_of_application", "aus_1",
]

#: Cột có trong df_sach nhưng không đưa vào mô hình.
COT_BO_QUA = {
    "reverse_mortgage": "gần như hằng số (chỉ 7 hồ sơ = 1)",
    "negative_amortization": "gần như hằng số (chỉ 9 hồ sơ = 1)",
    "derived_loan_product_type": "trùng thông tin loan_type × lien_status",
    "derived_dwelling_category": "trùng thông tin construction_method × total_units",
    "intro_rate_period": "đã chuyển thành has_intro_rate (thiếu ~80%)",
}

#: Các cột tract_* dùng số 0 làm mã thiếu dữ liệu.
COT_TRACT = [
    "tract_population", "ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage",
    "tract_owner_occupied_units", "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units",
]

#: Biến lệch phải nặng -> log1p (quy tắc cố định, không fit trên dữ liệu).
COT_LOG = ["loan_amount", "income", "property_value", "loan_to_income"]

#: Cấu hình mặc định của build_preprocessor.
CAU_HINH_MAC_DINH: dict[str, Any] = {
    "imputer_num": "median",       # mean | median | knn | iterative
    "knn_k": 5,                    # số láng giềng khi imputer_num = "knn"
    "add_indicator": True,         # thêm cột đánh dấu giá trị thiếu cho biến số
    "imputer_cat": "constant",     # constant ("missing") | most_frequent
    "encoder": "onehot",           # onehot | ordinal
    "onehot_min_frequency": None,  # vd 50: gộp các mức xuất hiện < 50 lần vào "infrequent"
    "scaler": "standard",          # none | standard | minmax | robust
    "minmax_range": (0, 1),        # feature_range khi scaler = "minmax", vd (0, 1) hoặc (-1, 1)
    "log_transform": True,         # log1p cho các cột trong COT_LOG
}


# --------------------------------------------------------------------------------------
# BƯỚC 1 - LÀM SẠCH BỔ SUNG (quy tắc cố định, không học tham số)
# --------------------------------------------------------------------------------------
def _sang_chuoi(s: pd.Series) -> pd.Series:
    """Đưa một cột phân loại về dạng chuỗi (object), giữ NaN là np.nan.

    Mã số 1.0 -> "1"; tránh dùng StringDtype để chạy giống nhau trên pandas 2.x và 3.x.
    """
    if pd.api.types.is_numeric_dtype(s):
        s = pd.to_numeric(s, errors="coerce").astype("float64")
        out = s.map(lambda v: np.nan if np.isnan(v) else str(int(round(v))))
    else:
        s = s.astype(object)
        out = s.where(s.notna(), np.nan).map(lambda v: v if isinstance(v, float) else str(v))
    return out.astype(object)


class LamSachBoSung(BaseEstimator, TransformerMixin):
    """Làm sạch bổ sung trên df_sach, trả về DataFrame gồm biến số + biến phân loại.

    - Số 0 ở các cột tract_* là mã thiếu -> NaN.
    - Ép mọi biến số về float64 (kể cả kiểu nullable Int16/Int32 của pandas).
    - Tạo đặc trưng suy ra: is_exempt, has_coapplicant, has_intro_rate, loan_to_income.
    - Clip loan_to_value_ratio vào [0, 150]; log1p các biến lệch nặng (tuỳ chọn).
    - Đưa biến phân loại về dạng chuỗi để encoder coi là phân loại.
    """

    def __init__(self, log_transform: bool = True):
        self.log_transform = log_transform

    def fit(self, X: pd.DataFrame, y=None):
        thieu = [c for c in COT_SO_GOC + COT_PHAN_LOAI if c not in X.columns]
        if thieu:
            raise KeyError(f"Thiếu cột đầu vào: {thieu}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        out = pd.DataFrame(index=X.index)

        # Biến số gốc -> float64
        for c in COT_SO_GOC:
            out[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")

        # Mã thiếu ở các cột tract: tract_population = 0 nghĩa là thiếu cả dòng thông tin
        # địa bàn; ngoài ra median_age = 0 và income_percentage = 0 cũng là mã thiếu.
        khong_tract = out["tract_population"] == 0
        out.loc[khong_tract, COT_TRACT] = np.nan
        for c in ["ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage",
                  "tract_median_age_of_housing_units"]:
            out.loc[out[c] == 0, c] = np.nan

        # is_exempt: hồ sơ của tổ chức được miễn báo cáo một phần. Ở bước cơ bản, mã 1111
        # (Exempt) của business_or_commercial_purpose đã thành NaN, và cột này không có
        # nguồn thiếu nào khác -> NaN ở cột này = hồ sơ Exempt.
        exempt = X["business_or_commercial_purpose"].isna()
        out["is_exempt"] = exempt.astype("float64")

        # has_coapplicant: mã 10 = không có người đồng vay; Exempt -> không biết (NaN).
        co = pd.to_numeric(X["co_applicant_credit_score_type"], errors="coerce")
        out["has_coapplicant"] = np.where(co.isna(), np.nan, (co != 10).astype("float64"))

        # has_intro_rate: có giai đoạn lãi suất ưu đãi (khoản vay lãi suất điều chỉnh).
        # intro_rate_period thiếu vì "NA" (không áp dụng) -> 0; thiếu vì Exempt -> NaN.
        intro = pd.to_numeric(X["intro_rate_period"], errors="coerce")
        out["has_intro_rate"] = np.where(intro.notna(), 1.0, np.where(exempt, np.nan, 0.0))

        # loan_to_income: loan_amount (USD) / income (nghìn USD); chỉ tính khi income > 0.
        inc = out["income"].where(out["income"] > 0)
        out["loan_to_income"] = out["loan_amount"] / (inc * 1000.0)
        out.loc[out["income"] < 0, "income"] = np.nan

        out["loan_to_value_ratio"] = out["loan_to_value_ratio"].clip(0, 150)
        if self.log_transform:
            for c in COT_LOG:
                out[c] = np.log1p(out[c].clip(lower=0))

        for c in COT_PHAN_LOAI:
            out[c] = _sang_chuoi(X[c])
        # Thứ tự cột cố định, khớp với get_feature_names_out
        return out[COT_SO_GOC + COT_SUY_RA + COT_PHAN_LOAI]

    def get_feature_names_out(self, input_features=None):
        return np.array(COT_SO_GOC + COT_SUY_RA + COT_PHAN_LOAI, dtype=object)


# --------------------------------------------------------------------------------------
# BƯỚC 2 - BUILD PREPROCESSOR CÓ CẤU HÌNH
# --------------------------------------------------------------------------------------
def _tao_imputer_so(cfg: dict) -> Any:
    kieu, chi_bao = cfg["imputer_num"], cfg["add_indicator"]
    if kieu in ("mean", "median"):
        return SimpleImputer(strategy=kieu, add_indicator=chi_bao)
    if kieu == "knn":
        return KNNImputer(n_neighbors=cfg["knn_k"], add_indicator=chi_bao)
    if kieu == "iterative":
        return IterativeImputer(max_iter=10, random_state=42, add_indicator=chi_bao)
    raise ValueError(f"imputer_num không hợp lệ: {kieu!r}")


def _tao_scaler(cfg: dict) -> Any:
    kieu = cfg["scaler"]
    if kieu == "none":
        return "passthrough"
    if kieu == "standard":
        return StandardScaler()
    if kieu == "minmax":
        return MinMaxScaler(feature_range=tuple(cfg["minmax_range"]))
    if kieu == "robust":
        return RobustScaler()
    raise ValueError(f"scaler không hợp lệ: {kieu!r}")


def _tao_encoder(cfg: dict) -> Any:
    kieu = cfg["encoder"]
    if kieu == "onehot":
        return OneHotEncoder(handle_unknown="infrequent_if_exist" if cfg["onehot_min_frequency"] else "ignore",
                             min_frequency=cfg["onehot_min_frequency"], sparse_output=False)
    if kieu == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    raise ValueError(f"encoder không hợp lệ: {kieu!r}")


def build_preprocessor(cfg: dict | None = None, **ghi_de) -> Pipeline:
    """Tạo pipeline tiền xử lý nâng cao theo cấu hình.

    Parameters
    ----------
    cfg : dict | None
        Cấu hình (xem ``CAU_HINH_MAC_DINH``); khoá nào thiếu sẽ lấy giá trị mặc định.
    **ghi_de
        Ghi đè nhanh từng khoá, vd ``build_preprocessor(scaler="robust")``.

    Returns
    -------
    sklearn.pipeline.Pipeline
        ``LamSachBoSung`` -> ``ColumnTransformer``:
        - biến số: imputer (+ cột đánh dấu thiếu) -> scaler
        - biến phân loại: imputer -> encoder (không scale)
        Chưa gồm PCA và mô hình (phần Sprint 2 ghép thêm phía sau).
    """
    cfg = {**CAU_HINH_MAC_DINH, **(cfg or {}), **ghi_de}
    la = set(cfg) - set(CAU_HINH_MAC_DINH)
    if la:
        raise KeyError(f"Khoá cấu hình không hợp lệ: {sorted(la)}")

    nhanh_so = Pipeline([("imputer", _tao_imputer_so(cfg)), ("scaler", _tao_scaler(cfg))])
    imp_cat = (SimpleImputer(strategy="constant", fill_value="missing")
               if cfg["imputer_cat"] == "constant" else SimpleImputer(strategy="most_frequent"))
    nhanh_phan_loai = Pipeline([("imputer", imp_cat), ("encoder", _tao_encoder(cfg))])

    cot = ColumnTransformer(
        [("so", nhanh_so, COT_SO_GOC + COT_SUY_RA),
         ("phan_loai", nhanh_phan_loai, COT_PHAN_LOAI)],
        remainder="drop",
    )
    return Pipeline([("lam_sach", LamSachBoSung(log_transform=cfg["log_transform"])),
                     ("cot", cot)])


# --------------------------------------------------------------------------------------
# HÀM PHỤ TRỢ
# --------------------------------------------------------------------------------------
def kiem_tra_khong_ro_ri(X: pd.DataFrame) -> None:
    """Báo lỗi nếu X còn cột rò rỉ nhãn, thuộc tính được bảo vệ hoặc cột tạo nhãn."""
    cam = [c for c in X.columns
           if c in COT_RO_RI or c.startswith(TIEN_TO_BAO_VE) or c in ("action_taken", COT_NHAN)]
    if cam:
        raise ValueError(f"Đầu vào còn cột không được dùng làm đặc trưng: {cam}")


def chia_train_test(df_sach: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Tách X, y rồi chia train/test phân tầng theo nhãn ``denied``.

    Returns
    -------
    (X_train, X_test, y_train, y_test)
    """
    y = df_sach[COT_NHAN].astype(int)
    X = df_sach.drop(columns=[COT_NHAN])
    kiem_tra_khong_ro_ri(X)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
