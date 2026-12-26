"""Kiểu vẽ thống nhất cho mọi hình trong báo cáo (ảnh tĩnh PNG, nền sáng)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import FIG_DIR, TAB_DIR

# Bảng màu phân loại cố định (dùng theo thứ tự, không xoay vòng)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#666666"
SEQ = "Blues"          # thang tuần tự một màu
DIV = "RdBu_r"         # thang phân kỳ cho ma trận tương quan

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": "#191919",
    "axes.grid": True,
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def savefig(fig, name):
    """Lưu hình theo số hình trong báo cáo, ví dụ name='Hinh_1_1_phan_bo_nhan'."""
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def savetab(df, name, index=False, floatfmt=None):
    """Lưu bảng theo số bảng trong báo cáo (CSV, dấu chấm thập phân, UTF-8)."""
    path = TAB_DIR / f"{name}.csv"
    if floatfmt is not None:
        df = df.copy()
        for c in df.select_dtypes("number").columns:
            df[c] = df[c].round(floatfmt)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path
