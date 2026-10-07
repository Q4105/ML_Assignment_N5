"""
modules/preprocessing.py
========================
Tiền xử lý cơ bản cho bộ dữ liệu HMDA (Home Mortgage Disclosure Act) - Wisconsin 2023
(file gốc: ``actions_taken_1-2-3_loan_purposes_1_state_WI.csv``).

Phạm vi của module này (bước "Tiền xử lý cơ bản"):

1. **Định dạng dữ liệu**
   - Chuẩn hoá tên cột (bỏ khoảng trắng, thay ``-``/khoảng trắng bằng ``_``).
   - Thay các mã đặc biệt của HMDA (``Exempt``, ``1111``, ``8888``, ``9999``) bằng ``NaN``.
   - Ép kiểu các cột số đang bị lưu dưới dạng chuỗi (do lẫn chữ ``Exempt``).
   - Chuyển các cột dạng khoảng (tuổi, debt-to-income, số căn hộ) về dạng số.
   - Chuẩn hoá biến Yes/No và tối ưu kiểu dữ liệu.

2. **Loại bỏ cột thừa**
   - Cột hằng số (chỉ có 1 giá trị duy nhất).
   - Cột định danh / địa lý chi tiết (``lei``, ``census_tract``, ``county_code``...).
   - Cột gây rò rỉ dữ liệu: chỉ có giá trị *sau* khi đã có quyết định về hồ sơ
     (lý do từ chối, lãi suất và chi phí khi giải ngân, bên mua khoản vay...).
   - Thuộc tính nhân khẩu được bảo vệ (chủng tộc, dân tộc, giới tính, tuổi...).
   - Cột thiếu dữ liệu quá nhiều (mặc định > 90%).

3. **Tạo nhãn** ``denied`` (1 = bị từ chối) rồi bỏ ``action_taken``.

Module được thiết kế để dùng lại từ notebook ``Preprocessing.ipynb`` hoặc import trực tiếp:

    >>> from modules.preprocessing import tien_xu_ly_du_lieu
    >>> df_sach, bao_cao = tien_xu_ly_du_lieu("data/raw.csv")
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# CẤU HÌNH
# --------------------------------------------------------------------------------------

#: Cột định danh / địa lý chi tiết - không mang thông tin dự báo, dễ gây overfitting.
COT_DINH_DANH = [
    "lei",                 # mã tổ chức tín dụng
    "census_tract",        # mã vùng điều tra dân số (độ chi tiết rất cao)
    "county_code",         # mã quận
    "derived_msa_md",      # mã vùng đô thị
    "state_code",          # chỉ có 1 giá trị (WI)
    "activity_year",       # chỉ có 1 giá trị (2023)
]

#: Cột rò rỉ dữ liệu: chỉ có giá trị *sau* khi đã có quyết định về hồ sơ.
#: - denial_reason_*: lý do từ chối, chỉ có ở hồ sơ bị từ chối.
#: - interest_rate, rate_spread, các cột chi phí/phí: chỉ có khi khoản vay được giải ngân.
#: - hoepa_status, purchaser_type, initially_payable_to_institution: mọi hồ sơ không
#:   giải ngân đều mang mã "không áp dụng" -> để lộ kết quả hồ sơ.
COT_RO_RI = [
    "denial_reason_1", "denial_reason_2", "denial_reason_3", "denial_reason_4",
    "interest_rate", "rate_spread", "hoepa_status", "total_loan_costs", "total_points_and_fees",
    "origination_charges", "discount_points", "lender_credits", "purchaser_type",
    "initially_payable_to_institution",
]

#: Thuộc tính nhân khẩu được bảo vệ: quyết định tín dụng không được dựa trên các
#: thuộc tính này. Bỏ mọi cột có tên bắt đầu bằng các tiền tố dưới đây
#: (gồm cả các cột *_1.._5, *_observed, *_age_above_62).
TIEN_TO_BAO_VE = (
    "derived_ethnicity", "derived_race", "derived_sex",
    "applicant_ethnicity", "co_applicant_ethnicity", "applicant_race", "co_applicant_race",
    "applicant_sex", "co_applicant_sex", "applicant_age", "co_applicant_age",
    "tract_minority_population_percent",
)

#: Ngưỡng tỷ lệ thiếu để loại cột (0.90 = loại cột thiếu trên 90%).
NGUONG_THIEU = 0.90

#: Token đặc biệt của HMDA mang nghĩa "được miễn khai báo".
TOKEN_EXEMPT = "Exempt"

#: Các cột thực chất là số nhưng bị lưu dạng chuỗi vì lẫn token ``Exempt``.
COT_SO_DANG_CHUOI = [
    "loan_to_value_ratio",
    "interest_rate",
    "rate_spread",
    "total_loan_costs",
    "total_points_and_fees",
    "origination_charges",
    "discount_points",
    "lender_credits",
    "loan_term",
    "prepayment_penalty_term",
    "intro_rate_period",
    "property_value",
    "multifamily_affordable_units",
]

#: Mã "không áp dụng / không có" của HMDA -> NaN.
#: Lưu ý: các cột tuổi là thuộc tính được bảo vệ nên đã bị ``loai_bo_cot_thua`` bỏ
#: trước bước định dạng; cấu hình tuổi ở đây và bên dưới chỉ còn tác dụng khi gọi
#: ``dinh_dang_du_lieu`` trực tiếp (ví dụ để thống kê mô tả trong EDA).
MA_KHONG_AP_DUNG = {
    "applicant_age": ["8888"],
    "co_applicant_age": ["8888", "9999"],
    "applicant_age_above_62": ["8888"],
    "co_applicant_age_above_62": ["8888"],
}

#: Quy đổi các cột dạng khoảng về giá trị số (lấy trung điểm khoảng).
QUY_DOI_KHOANG = {
    "applicant_age": {
        "<25": 24, "25-34": 29.5, "35-44": 39.5, "45-54": 49.5,
        "55-64": 59.5, "65-74": 69.5, ">74": 75,
    },
    "co_applicant_age": {
        "<25": 24, "25-34": 29.5, "35-44": 39.5, "45-54": 49.5,
        "55-64": 59.5, "65-74": 69.5, ">74": 75,
    },
    "debt_to_income_ratio": {
        "<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 60,
    },
    "total_units": {
        "1": 1, "2": 2, "3": 3, "4": 4,
        "5-24": 14.5, "25-49": 37, "50-99": 74.5, "100-149": 124.5, ">149": 150,
    },
}

#: Biến Yes/No -> 1/0.
COT_YES_NO = ["applicant_age_above_62", "co_applicant_age_above_62"]

#: Ngưỡng số giá trị duy nhất để coi một cột chuỗi là biến phân loại (category).
NGUONG_CATEGORY = 50


# --------------------------------------------------------------------------------------
# HÀM PHỤ TRỢ
# --------------------------------------------------------------------------------------
def _la_cot_van_ban(s: pd.Series) -> bool:
    """True nếu cột là chuỗi/đối tượng (không phải số, không phải ngày)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def chuan_hoa_ten_cot(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hoá tên cột: chữ thường, thay ký tự không phải chữ/số bằng ``_``.

    Ví dụ: ``'derived_msa-md' -> 'derived_msa_md'``, ``'aus-1' -> 'aus_1'``.
    """
    df = df.copy()
    df.columns = [
        re.sub(r"[^0-9a-z]+", "_", str(c).strip().lower()).strip("_")
        for c in df.columns
    ]
    return df


def _thong_ke_thieu(df: pd.DataFrame) -> pd.Series:
    """Tỷ lệ thiếu (0..1) của từng cột, sắp xếp giảm dần."""
    return df.isna().mean().sort_values(ascending=False)


def _bang_bao_cao(df_truoc: pd.DataFrame, df_sau: pd.DataFrame,
                  da_bo: dict[str, list[str]]) -> dict[str, Any]:
    """Tạo dict báo cáo tóm tắt kết quả tiền xử lý."""
    return {
        "so_dong": int(df_truoc.shape[0]),
        "so_cot_truoc": int(df_truoc.shape[1]),
        "so_cot_sau": int(df_sau.shape[1]),
        "so_cot_da_bo": int(sum(len(v) for v in da_bo.values())),
        "so_cot_them_moi": int(
            df_sau.shape[1] - (df_truoc.shape[1] - sum(len(v) for v in da_bo.values()))
        ),
        "cot_da_bo": da_bo,
        "ty_le_thieu_truoc": float(df_truoc.isna().mean().mean()),
        "ty_le_thieu_sau": float(df_sau.isna().mean().mean()),
    }


# --------------------------------------------------------------------------------------
# BƯỚC 1 - LOẠI BỎ CỘT THỪA
# --------------------------------------------------------------------------------------
def loai_bo_cot_thua(
    df: pd.DataFrame,
    ngung_thieu: float = NGUONG_THIEU,
    cot_dinh_danh: list[str] | None = None,
    cot_ro_ri: list[str] | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Loại bỏ các cột không có giá trị cho việc mô hình hoá.

    Thứ tự loại bỏ: (1) cột định danh -> (2) cột rò rỉ dữ liệu ->
    (2b) thuộc tính được bảo vệ -> (3) cột hằng số -> (4) cột thiếu quá ngưỡng.

    Returns
    -------
    (df_sach, da_bo)
        ``df_sach`` là DataFrame đã lọc, ``da_bo`` là dict
        ``{"lý do": [tên cột bị bỏ]}``.
    """
    cot_dinh_danh = COT_DINH_DANH if cot_dinh_danh is None else cot_dinh_danh
    cot_ro_ri = COT_RO_RI if cot_ro_ri is None else cot_ro_ri

    da_bo: dict[str, list[str]] = {}
    df = df.copy()

    # (1) Cột định danh / địa lý chi tiết.
    bo = [c for c in cot_dinh_danh if c in df.columns]
    df = df.drop(columns=bo)
    da_bo["Cot dinh danh / dia ly"] = bo

    # (2) Cột rò rỉ dữ liệu.
    bo = [c for c in cot_ro_ri if c in df.columns]
    df = df.drop(columns=bo)
    da_bo["Cot ro ri du lieu (leakage)"] = bo

    # (2b) Thuộc tính nhân khẩu được bảo vệ.
    bo = [c for c in df.columns if c.startswith(TIEN_TO_BAO_VE)]
    df = df.drop(columns=bo)
    da_bo["Thuoc tinh duoc bao ve"] = bo

    # (3) Cột hằng số (chỉ 1 giá trị duy nhất).
    bo = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    df = df.drop(columns=bo)
    da_bo["Cot hang so"] = bo

    # (4) Cột thiếu quá nhiều.
    ty_le = _thong_ke_thieu(df)
    bo = [c for c in df.columns if c in ty_le.index and ty_le[c] > ngung_thieu]
    df = df.drop(columns=bo)
    da_bo[f"Cot thieu tren {ngung_thieu:.0%}"] = bo

    if verbose:
        print(f"  [Loai cot] {sum(len(v) for v in da_bo.values())} cot bi loai bo:")
        for ly_do, cols in da_bo.items():
            print(f"    - {ly_do}: {len(cols)} cot")
            if cols:
                print(f"      {cols}")

    return df, da_bo


# --------------------------------------------------------------------------------------
# BƯỚC 2 - ĐỊNH DẠNG DỮ LIỆU
# --------------------------------------------------------------------------------------
def dinh_dang_du_lieu(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Chuẩn hoá giá trị và kiểu dữ liệu của từng cột."""
    df = df.copy()

    # 2.1 - Cắt khoảng trắng thừa ở mọi cột chuỗi.
    for col in df.columns:
        if _la_cot_van_ban(df[col]):
            df[col] = df[col].astype("string").str.strip()

    # 2.2 - Thay token 'Exempt' bằng NaN rồi ép kiểu số cho các cột số.
    for col in df.columns:
        if _la_cot_van_ban(df[col]):
            df[col] = df[col].replace(TOKEN_EXEMPT, pd.NA)
    for col in COT_SO_DANG_CHUOI:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2.3 - Xử lý mã đặc biệt TRƯỚC khi ép kiểu số (nếu không sẽ bị hiểu nhầm
    #       thành giá trị số 8888/9999).
    for col, ma in MA_KHONG_AP_DUNG.items():
        if col in df.columns:
            df[col] = df[col].astype("string").replace({m: np.nan for m in ma})

    # 2.4 - Quy đổi cột dạng khoảng (tuổi, DTI, số căn hộ) về giá trị số.
    #       Đổi sang object trước khi thay chuỗi bằng số: với pandas 2.x (bản trên
    #       Colab), StringArray không cho gán giá trị số và báo TypeError
    #       "Cannot set non-string value ... into a StringArray".
    for col, bang_quy_doi in QUY_DOI_KHOANG.items():
        if col in df.columns:
            s = df[col].astype("object")
            s = s.where(s.notna(), np.nan).map(lambda v: bang_quy_doi.get(v, v))
            df[col] = pd.to_numeric(s, errors="coerce").astype("float64")
    # Mã 1111 = "Exempt" (được miễn khai báo) trong các cột mã hoá bằng số nguyên.
    for col in df.columns:
        if pd.api.types.is_integer_dtype(df[col]) and (df[col] == 1111).any():
            df[col] = df[col].replace(1111, np.nan)

    # 2.5 - Chuẩn hoá biến Yes/No -> 1/0.
    for col in COT_YES_NO:
        if col in df.columns:
            df[col] = (
                df[col].astype("string").str.strip().str.lower()
                .map({"yes": 1, "no": 0}).astype("float")
            )

    # 2.6 - Tối ưu kiểu dữ liệu: số thực -> float32, số nguyên -> int nhỏ nhất.
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    # 2.7 - Đánh dấu biến phân loại dạng chuỗi (ít giá trị) là 'category'.
    for col in df.columns:
        if _la_cot_van_ban(df[col]) and df[col].nunique(dropna=True) <= NGUONG_CATEGORY:
            df[col] = df[col].astype("category")

    if verbose:
        print("  [Dinh dang] Da chuan hoa gia tri va kieu du lieu cho tat ca cac cot.")

    return df


def tao_nhan_nhi_phan(df: pd.DataFrame, cot_goc: str = "action_taken",
                      cot_moi: str = "denied") -> pd.DataFrame:
    """Tạo nhãn nhị phân từ ``action_taken`` rồi bỏ cột gốc.

    HMDA: 1 = được duyệt và giải ngân, 2 = được duyệt nhưng không nhận,
    3 = bị từ chối.  => ``denied = 1`` nếu action_taken == 3, ngược lại 0.

    Lớp dương là lớp thiểu số (bị từ chối, ~9%) để precision/recall/F1 và PR-AUC
    phản ánh đúng khả năng phát hiện hồ sơ bị từ chối. Cột ``action_taken`` bị bỏ
    sau khi tạo nhãn vì nó chính là đáp án (rò rỉ nhãn).
    """
    df = df.copy()
    if cot_goc in df.columns:
        df[cot_moi] = (df[cot_goc] == 3).astype("int8")
        df = df.drop(columns=[cot_goc])
    return df


# --------------------------------------------------------------------------------------
# HÀM PIPELINE CHÍNH
# --------------------------------------------------------------------------------------
def tien_xu_ly_du_lieu(
    nguon: str | pd.DataFrame,
    ngung_thieu: float = NGUONG_THIEU,
    tao_nhan: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Chạy toàn bộ pipeline tiền xử lý cơ bản.

    Parameters
    ----------
    nguon : str | pd.DataFrame
        Đường dẫn file CSV **hoặc** DataFrame đã đọc sẵn.
    ngung_thieu : float
        Loại cột có tỷ lệ thiếu lớn hơn ngưỡng này (mặc định 0.90).
    tao_nhan : bool
        Có tạo cột nhãn nhị phân ``denied`` (1 = bị từ chối) và bỏ ``action_taken``
        hay không.
    verbose : bool
        In tiến trình ra màn hình.

    Returns
    -------
    (df_sach, bao_cao)
    """
    # 0. Đọc dữ liệu.
    if isinstance(nguon, pd.DataFrame):
        df = nguon.copy()
        nguon_mo_ta = "DataFrame"
    else:
        df = pd.read_csv(nguon, low_memory=False)
        nguon_mo_ta = str(nguon)

    # 0.1 - Loại bỏ dòng trùng lặp hoàn toàn ngay từ dữ liệu gốc.
    so_dong_truoc, so_trung_lap = df.shape[0], int(df.duplicated().sum())
    if so_trung_lap:
        df = df.drop_duplicates().reset_index(drop=True)

    if verbose:
        print(f"1. Doc du lieu tu: {nguon_mo_ta}")
        print(f"   -> Kich thuoc ban dau: {so_dong_truoc:,} dong x {df.shape[1]} cot")
        print(f"   -> Da loai {so_trung_lap:,} dong trung lap")

    df_truoc = df.copy()

    # 1. Chuẩn hoá tên cột.
    df = chuan_hoa_ten_cot(df)

    # 2. Loại bỏ cột thừa.
    df, da_bo = loai_bo_cot_thua(df, ngung_thieu=ngung_thieu, verbose=verbose)

    # 3. Định dạng dữ liệu.
    df = dinh_dang_du_lieu(df, verbose=verbose)

    # 4. (Tuỳ chọn) Tạo nhãn nhị phân.
    if tao_nhan:
        df = tao_nhan_nhi_phan(df)

    bao_cao = _bang_bao_cao(df_truoc, df, da_bo)
    bao_cao["so_dong_trung_lap_da_bo"] = so_trung_lap

    if verbose:
        print("\n2. KET QUA TIEN XU LY:")
        print(f"   -> Kich thuoc sau: {df.shape[0]:,} dong x {df.shape[1]} cot")
        print(f"   -> Da loai bo: {bao_cao['so_cot_da_bo']} cot"
              + (f", them moi {bao_cao['so_cot_them_moi']} cot"
                 if bao_cao["so_cot_them_moi"] else ""))
        print(f"   -> Ty le thieu trung binh: "
              f"{bao_cao['ty_le_thieu_truoc']:.2%} -> {bao_cao['ty_le_thieu_sau']:.2%}")

    return df, bao_cao


def luu_du_lieu_sach(df: pd.DataFrame, duong_dan: str = "data/cleaned_hmda.csv") -> str:
    """Lưu DataFrame đã làm sạch ra file CSV (không ghi index)."""
    import os

    thu_muc = os.path.dirname(duong_dan)
    if thu_muc:
        os.makedirs(thu_muc, exist_ok=True)
    df.to_csv(duong_dan, index=False)
    return duong_dan
