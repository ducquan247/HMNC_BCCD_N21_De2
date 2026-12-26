"""Tải bộ dữ liệu Default of Credit Card Clients (UCI, mã 350) vào thư mục data/.

    python data/download_data.py

Nguồn gốc: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (CC BY 4.0)
Tệp dùng trong báo cáo: "default of credit card clients.xls", 5.539.328 byte,
SHA-256 30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933 (tải ngày 26/12/2026).
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
NAME = "default of credit card clients.xls"
SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
OUT = Path(__file__).resolve().parent / NAME


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    if not OUT.exists():
        print("Đang tải", URL)
        data = urllib.request.urlopen(URL, timeout=120).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            member = [m for m in z.namelist() if m.endswith(".xls")][0]
            OUT.write_bytes(z.read(member))
    digest = sha256(OUT)
    print(f"Tệp: {OUT}\nKích thước: {OUT.stat().st_size:,} byte\nSHA-256: {digest}")
    print("KHỚP với tệp dùng trong báo cáo." if digest == SHA256 else
          "CẢNH BÁO: mã băm khác tệp dùng trong báo cáo - kết quả có thể sai khác.")
