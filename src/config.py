"""Cấu hình chung cho toàn bộ dự án - Nhóm 21, Đề 2.

Mọi phép ngẫu nhiên dùng SEED = 2026 + G (G = 21 -> SEED = 2047).
Có thể đổi SEED khi chạy: python run_all.py --seed 2047
"""
import os
from pathlib import Path

G = 21
SEED = int(os.environ.get("HMNC_SEED", 2026 + G))

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_FILE = DATA_DIR / "default of credit card clients.xls"
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
TAB_DIR = RESULTS / "tables"
CACHE_DIR = RESULTS / "cache"
for _d in (FIG_DIR, TAB_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TARGET = "DEFAULT"          # 1 = vỡ nợ tháng tới, 0 = không vỡ nợ

# Nhóm cột gốc
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{k}" for k in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{k}" for k in range(1, 7)]
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]          # thang định danh
NUM_COLS = ["LIMIT_BAL", "AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS
SENSITIVE = ["SEX", "MARRIAGE", "AGE"]

# Chi phí nghiệp vụ (R3): bỏ sót 1 khách vỡ nợ = 5, can thiệp nhầm = 1
C_FN, C_FP = 5.0, 1.0
