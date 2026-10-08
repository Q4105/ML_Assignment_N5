"""
modules/data.py
===============
Tải dữ liệu HMDA Wisconsin 2023 về thư mục data/.

Cách dùng trong notebook:

    from modules.data import tai_du_lieu
    duong_dan = tai_du_lieu()   # chưa có file thì tải về data/, có rồi thì dùng luôn
"""

import hashlib
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request

TEN_FILE = "actions_taken_1-2-3_loan_purposes_1_state_WI.csv"

# Link chính thức: HMDA Data Browser API (FFIEC/CFPB), bang WI, năm 2023,
# kết quả hồ sơ 1/2/3, vay mua nhà.
URL_API = ("https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
           "?states=WI&years=2023&actions_taken=1,2,3&loan_purposes=1")

# Bản ghim trên GitHub Release của nhóm. Link Release chỉ tải được khi repo đã public,
# nên tạm để trống. Khi có link thì điền vào đây, link này sẽ được thử trước link API.
URL_BAN_GHIM = ""

# Bản dữ liệu nhóm đã dùng. API luôn trả về bản mới nhất của năm 2023, nên nếu
# dữ liệu được cập nhật thì checksum sẽ khác (chỉ cảnh báo, không dừng notebook).
SHA256_BAN_GOC = "f3a501f98c15623e7f80e22a97cef13bd514eeefb5e3ceeec95f21417c979459"
SO_HO_SO_BAN_GOC = 68491


def _tai_bang_lenh(url, tam):
    """Tải bằng wget hoặc curl nếu máy có. Trả về True nếu tải được."""
    lenh = []
    if shutil.which("wget"):
        lenh.append(["wget", "-q", "--tries=3", "--timeout=120", "-O", tam, url])
    if shutil.which("curl"):
        lenh.append(["curl", "-fsSL", "--retry", "3", "--max-time", "600", "-o", tam, url])
    for l in lenh:
        kq = subprocess.run(l, capture_output=True, text=True)
        if kq.returncode == 0 and os.path.exists(tam) and os.path.getsize(tam) > 0:
            return True
        print(f"   {l[0]} khong tai duoc (ma loi {kq.returncode})")
    return False


def _tai_bang_python(url, tam, so_lan_thu=3, timeout=300):
    """Tải bằng urllib (dùng khi máy không có wget/curl)."""
    for lan in range(1, so_lan_thu + 1):
        try:
            yeu_cau = urllib.request.Request(url, headers={"User-Agent": "Wget/1.21.2", "Accept": "*/*"})
            with urllib.request.urlopen(yeu_cau, timeout=timeout) as resp, open(tam, "wb") as f:
                shutil.copyfileobj(resp, f, 1 << 20)
            return
        except Exception as e:
            # Lỗi 4xx (link sai, bị chặn) thì thử lại cũng vô ích
            khong_thu_lai = isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500
            if lan == so_lan_thu or khong_thu_lai:
                raise
            print(f"   Lan {lan} loi ({e}), thu lai...")
            time.sleep(3 * lan)


def _tai_file(url, dich):
    """Tải url vào file dich. Ưu tiên wget/curl vì server của HMDA có thể chặn
    yêu cầu gửi từ thư viện Python (lỗi 403). Ghi ra file tạm rồi mới đổi tên,
    để không bao giờ còn lại một file tải dở trong data/."""
    tam = dich + ".part"
    try:
        if not _tai_bang_lenh(url, tam):
            _tai_bang_python(url, tam)
        # API có thể trả về thông báo lỗi thay vì CSV, nên kiểm tra dòng tiêu đề
        with open(tam, "rb") as f:
            tieu_de = f.readline()
        if b"activity_year" not in tieu_de or b"action_taken" not in tieu_de:
            raise ValueError("noi dung tai ve khong phai file CSV cua HMDA")
        os.replace(tam, dich)
    finally:
        if os.path.exists(tam):
            os.remove(tam)


def kiem_tra_du_lieu(duong_dan):
    """Đếm số hồ sơ và so checksum với bản nhóm đã dùng. Trả về dict thông tin."""
    h = hashlib.sha256()
    so_dong, cuoi = 0, b"\n"
    with open(duong_dan, "rb") as f:
        for khoi in iter(lambda: f.read(1 << 20), b""):
            h.update(khoi)
            so_dong += khoi.count(b"\n")
            cuoi = khoi[-1:]
    if cuoi != b"\n":
        so_dong += 1
    so_ho_so = so_dong - 1  # trừ dòng tiêu đề
    trung = h.hexdigest() == SHA256_BAN_GOC

    print(f"   {so_ho_so:,} ho so | {os.path.getsize(duong_dan) / 1e6:.1f} MB")
    if trung:
        print("   Du lieu trung khop voi ban nhom da dung (SHA-256 giong nhau).")
    else:
        print(f"   Canh bao: du lieu khac ban nhom da dung ({SO_HO_SO_BAN_GOC:,} ho so). "
              "Co the API da cap nhat du lieu, ket qua co the lech nhe so voi bao cao.")
    return {"duong_dan": duong_dan, "so_ho_so": so_ho_so, "sha256": h.hexdigest(), "trung_ban_goc": trung}


def tai_du_lieu(thu_muc="data", ten_file=TEN_FILE, tai_lai=False):
    """Trả về đường dẫn file CSV trong thư mục data/.

    Nếu file chưa có (hoặc tai_lai=True) thì tải về, thử bản ghim trước (nếu có),
    sau đó đến link API.
    """
    os.makedirs(thu_muc, exist_ok=True)
    duong_dan = os.path.join(thu_muc, ten_file)

    if os.path.exists(duong_dan) and not tai_lai:
        print(f"Da co du lieu: {duong_dan}")
    else:
        loi = []
        for url in [u for u in (URL_BAN_GHIM, URL_API) if u]:
            print(f"Dang tai du lieu tu: {url}")
            t = time.time()
            try:
                _tai_file(url, duong_dan)
                print(f"   Tai xong sau {time.time() - t:.0f} giay -> {duong_dan}")
                break
            except Exception as e:
                loi.append(f"{url}: {e}")
                print(f"   Khong tai duoc: {e}")
        else:
            raise RuntimeError("Khong tai duoc du lieu tu link nao:\n" + "\n".join(loi))

    kiem_tra_du_lieu(duong_dan)
    return duong_dan
