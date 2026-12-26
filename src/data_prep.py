"""B1 - Đọc, làm sạch, chia dữ liệu và EDA.

Hàm chính:
    load_raw()      đọc tệp .xls gốc (2 dòng tiêu đề)
    clean(df)       làm sạch mã lạ, bỏ dòng trùng lặp hoàn toàn
    split(df)       chia phân tầng 60/20/20 theo SEED = 2026 + G
    get_data()      trả về (train, val, test) đã làm sạch, dùng ở mọi bước sau
    run_eda()       sinh Hình 1.1-1.6 và Bảng 1.1-1.4
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (DATA_FILE, SEED, TARGET, PAY_COLS, BILL_COLS, PAYAMT_COLS,
                    CAT_COLS, NUM_COLS, CACHE_DIR)
from plotstyle import plt, C, GRAY, DIV, savefig, savetab


# ----------------------------------------------------------------------------
# 1. Đọc dữ liệu
# ----------------------------------------------------------------------------
def load_raw(path=DATA_FILE):
    """Tệp .xls có 2 dòng tiêu đề (X1..X23 và tên biến) -> dùng header=1."""
    df = pd.read_excel(path, header=1)
    df = df.rename(columns={"default payment next month": TARGET}).set_index("ID")
    return df


# ----------------------------------------------------------------------------
# 2. Làm sạch
# ----------------------------------------------------------------------------
def clean(df, verbose=False):
    """Làm sạch theo các quy ước đã kiểm chứng trong EDA (Bảng 1.4).

    - EDUCATION: 1 cao học, 2 đại học, 3 phổ thông, 4 khác.
      Các mã 0, 5, 6 không có trong mô tả -> gộp vào 4 ("khác/không rõ").
    - MARRIAGE: 1 đã kết hôn, 2 độc thân, 3 khác. Mã 0 -> gộp vào 3.
    - PAY_x: giữ nguyên. -2 = không phát sinh chi tiêu, -1 = trả đủ,
      0 = trả tối thiểu (dư nợ quay vòng), k >= 1 = chậm k tháng.
    - Bỏ 35 dòng trùng lặp hoàn toàn (23 biến + nhãn giống hệt nhau),
      giữ lần xuất hiện đầu, để không có hai bản ghi y hệt ở hai tập khác nhau.
    """
    df = df.copy()
    n0 = len(df)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    dup = df.duplicated(keep="first")
    df = df[~dup]
    if verbose:
        print(f"  Bỏ {dup.sum()} dòng trùng lặp: {n0} -> {len(df)} khách hàng")
    return df


# ----------------------------------------------------------------------------
# 3. Chia dữ liệu: ngẫu nhiên, phân tầng theo nhãn, 60/20/20
# ----------------------------------------------------------------------------
def split(df, seed=SEED):
    idx = df.index.values
    y = df[TARGET].values
    idx_tmp, idx_te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    y_tmp = df.loc[idx_tmp, TARGET].values
    idx_tr, idx_va = train_test_split(idx_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    # kiểm tra: không khách hàng nào thuộc hai tập
    assert not (set(idx_tr) & set(idx_va) or set(idx_tr) & set(idx_te) or set(idx_va) & set(idx_te))
    return df.loc[np.sort(idx_tr)], df.loc[np.sort(idx_va)], df.loc[np.sort(idx_te)]


def get_data(seed=SEED, verbose=False):
    """Đọc + làm sạch + chia; lưu bộ nhớ đệm để các bước sau đọc nhanh."""
    cache = CACHE_DIR / f"clean_{seed}.pkl"
    if cache.exists():
        df = pd.read_pickle(cache)
    else:
        df = clean(load_raw(), verbose=verbose)
        df.to_pickle(cache)
    return split(df, seed)


# ----------------------------------------------------------------------------
# 4. EDA
# ----------------------------------------------------------------------------
DATA_DICT = [
    ("LIMIT_BAL", "Hạn mức tín dụng (cá nhân và gia đình)", "Đài tệ (NT$)", "số nguyên", "tỉ lệ"),
    ("SEX", "Giới tính: 1 nam, 2 nữ", "-", "phân loại", "định danh"),
    ("EDUCATION", "Học vấn: 1 cao học, 2 đại học, 3 phổ thông, 4 khác", "-", "phân loại", "định danh*"),
    ("MARRIAGE", "Hôn nhân: 1 đã kết hôn, 2 độc thân, 3 khác", "-", "phân loại", "định danh"),
    ("AGE", "Tuổi", "năm", "số nguyên", "tỉ lệ"),
    ("PAY_0", "Tình trạng trả nợ tháng 9/2005", "mã", "số nguyên", "thứ bậc"),
    ("PAY_2 … PAY_6", "Tình trạng trả nợ tháng 8 … 4/2005: -2 không chi tiêu, -1 trả đủ, "
                      "0 trả tối thiểu, k chậm k tháng", "mã", "số nguyên", "thứ bậc"),
    ("BILL_AMT1", "Dư nợ trên sao kê tháng 9/2005", "NT$", "số nguyên (có âm)", "khoảng"),
    ("BILL_AMT2 … BILL_AMT6", "Dư nợ trên sao kê tháng 8 … 4/2005", "NT$", "số nguyên (có âm)", "khoảng"),
    ("PAY_AMT1", "Số tiền đã trả trong tháng 9/2005", "NT$", "số nguyên ≥ 0", "tỉ lệ"),
    ("PAY_AMT2 … PAY_AMT6", "Số tiền đã trả trong tháng 8 … 4/2005", "NT$", "số nguyên ≥ 0", "tỉ lệ"),
    (TARGET, "Vỡ nợ tháng tới (default payment next month): 1 có, 0 không", "-", "nhị phân", "định danh"),
]


def run_eda(verbose=True):
    raw = load_raw()
    df = clean(raw, verbose=verbose)
    tr, va, te = split(df)
    out = {}

    # Bảng 1.1 - từ điển dữ liệu
    savetab(pd.DataFrame(DATA_DICT, columns=["Biến", "Ý nghĩa", "Đơn vị", "Kiểu", "Thang đo"]),
            "Bang_1_1_tu_dien_du_lieu")

    # Bảng 1.2 - thống kê mô tả (trên toàn bộ dữ liệu đã làm sạch, chỉ để mô tả)
    desc = df[NUM_COLS].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    desc["skew"] = df[NUM_COLS].skew()
    desc["missing"] = df[NUM_COLS].isna().sum()
    savetab(desc.reset_index().rename(columns={"index": "Biến"}), "Bang_1_2_thong_ke_mo_ta", floatfmt=2)

    # Bảng 1.3 - kích thước và tỉ lệ nhãn từng tập
    sizes = pd.DataFrame({
        "Tập": ["Huấn luyện", "Kiểm định", "Kiểm tra", "Tổng"],
        "Số khách hàng": [len(tr), len(va), len(te), len(df)],
        "Số vỡ nợ": [tr[TARGET].sum(), va[TARGET].sum(), te[TARGET].sum(), df[TARGET].sum()],
    })
    sizes["Tỉ lệ (%)"] = (100 * sizes["Số khách hàng"] / len(df)).round(1)
    sizes["Tỉ lệ vỡ nợ (%)"] = (100 * sizes["Số vỡ nợ"] / sizes["Số khách hàng"]).round(2)
    savetab(sizes, "Bang_1_3_chia_du_lieu")
    out["sizes"] = sizes

    # Bảng 1.4 - các vấn đề dữ liệu và cách xử lý
    issues = pd.DataFrame([
        ("EDUCATION có mã 0, 5, 6 không có trong mô tả",
         f"{int(raw['EDUCATION'].isin([0, 5, 6]).sum())} dòng", "Gộp vào 4 (khác/không rõ)"),
        ("MARRIAGE có mã 0 không có trong mô tả",
         f"{int((raw['MARRIAGE'] == 0).sum())} dòng", "Gộp vào 3 (khác)"),
        ("PAY_x có mã -2 và 0 không có trong mô tả",
         f"PAY_0=-2: {int((raw['PAY_0'] == -2).sum())}; PAY_0=0: {int((raw['PAY_0'] == 0).sum())}",
         "Giữ nguyên; diễn giải bằng BILL_AMT, PAY_AMT (Bảng 1.5)"),
        ("Dòng trùng lặp hoàn toàn (khác ID)",
         f"{int(raw.duplicated().sum())} dòng", "Bỏ, giữ bản đầu tiên"),
        ("BILL_AMT âm (khách trả thừa)",
         f"{int((raw[BILL_COLS] < 0).any(axis=1).sum())} khách có ít nhất 1 tháng âm",
         "Giữ (có ý nghĩa nghiệp vụ); cắt ngoại lai theo phân vị tập huấn luyện"),
        ("Phân phối lệch phải mạnh (LIMIT_BAL, BILL_AMT, PAY_AMT)",
         f"độ lệch PAY_AMT1 = {raw['PAY_AMT1'].skew():.1f}", "Cắt phân vị 0,5%-99,5% (fit trên huấn luyện); thêm biến log"),
        ("Giá trị thiếu", f"{int(raw.isna().sum().sum())}", "Không cần xử lý"),
    ], columns=["Vấn đề", "Mức độ", "Cách xử lý"])
    savetab(issues, "Bang_1_4_van_de_du_lieu")

    # Bảng 1.5 - kiểm chứng ý nghĩa mã PAY_0 bằng BILL_AMT1, PAY_AMT1
    rows = []
    for v in sorted(raw["PAY_0"].unique()):
        s = df[df["PAY_0"] == v]
        rows.append((v, len(s), (s["BILL_AMT1"] <= 0).mean(), (s["PAY_AMT1"] == 0).mean(),
                     (s["PAY_AMT1"] >= s["BILL_AMT2"]).mean(), s[TARGET].mean()))
    pay_check = pd.DataFrame(rows, columns=["PAY_0", "Số KH", "Tỉ lệ BILL_AMT1<=0",
                                            "Tỉ lệ PAY_AMT1=0", "Tỉ lệ PAY_AMT1>=BILL_AMT2", "Tỉ lệ vỡ nợ"])
    savetab(pay_check, "Bang_1_5_kiem_chung_ma_PAY", floatfmt=3)
    out["pay_check"] = pay_check

    # Bảng 1.6 - kiểm chứng giả định PAY_AMTk trả cho sao kê BILL_AMT(k+1)
    rows = []
    for k in range(1, 6):
        a = df[f"PAY_AMTk".replace("k", str(k))]
        rows.append((k, np.corrcoef(a, df[f"BILL_AMT{k}"])[0, 1], np.corrcoef(a, df[f"BILL_AMT{k+1}"])[0, 1],
                     ((a == df[f"BILL_AMT{k}"]) & (a > 0)).mean(), ((a == df[f"BILL_AMT{k+1}"]) & (a > 0)).mean()))
    timing = pd.DataFrame(rows, columns=["k", "corr(PAY_AMTk, BILL_AMTk)", "corr(PAY_AMTk, BILL_AMTk+1)",
                                         "Tỉ lệ PAY_AMTk = BILL_AMTk", "Tỉ lệ PAY_AMTk = BILL_AMTk+1"])
    savetab(timing, "Bang_1_6_kiem_chung_thoi_diem_tra_no", floatfmt=4)
    out["timing"] = timing

    # ---------- Hình 1.1: phân bố nhãn ----------
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(["Không vỡ nợ (0)", "Vỡ nợ (1)"], counts.values, color=[C[0], C[1]], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 300, f"{v:,} ({100 * v / len(df):.1f}%)".replace(",", " ").replace(".", ",").replace(" ", "."),
                ha="center", color="#191919")
    ax.set_ylabel("Số khách hàng")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.grid(axis="x", visible=False)
    savefig(fig, "Hinh_1_1_phan_bo_nhan")

    # ---------- Hình 1.2: tỉ lệ vỡ nợ theo PAY_0 ----------
    g = df.groupby("PAY_0")[TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar(g.index.astype(str), 100 * g["mean"], color=C[0], width=0.65)
    for x, (m, n) in zip(g.index.astype(str), g.values):
        ax.text(x, 100 * m + 1.5, f"n={int(n)}", ha="center", fontsize=8, color=GRAY)
    ax.axhline(100 * df[TARGET].mean(), color=GRAY, lw=1, ls="--")
    ax.text(-0.45, 100 * df[TARGET].mean() + 15, "đường đứt: trung bình 22,1%", color=GRAY, fontsize=8, ha="left")
    ax.set_xlabel("PAY_0 (tình trạng trả nợ tháng 9/2005)")
    ax.set_ylabel("Tỉ lệ vỡ nợ tháng tới (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    savefig(fig, "Hinh_1_2_ti_le_vo_no_theo_PAY0")

    # ---------- Hình 1.3: tỉ lệ vỡ nợ theo nhóm hạn mức ----------
    lb = [0, 50e3, 100e3, 200e3, 300e3, 500e3, 1.1e6]
    lab = ["≤50", "50-100", "100-200", "200-300", "300-500", ">500"]
    gl = df.groupby(pd.cut(df["LIMIT_BAL"], lb, labels=lab), observed=True)[TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(6, 3.3))
    ax.bar(gl.index.astype(str), 100 * gl["mean"], color=C[0], width=0.6)
    for x, (m, n) in zip(gl.index.astype(str), gl.values):
        ax.text(x, 100 * m + 0.8, f"n={int(n)}", ha="center", fontsize=8, color=GRAY)
    ax.set_xlabel("Hạn mức LIMIT_BAL (nghìn NT$)")
    ax.set_ylabel("Tỉ lệ vỡ nợ (%)")
    ax.grid(axis="x", visible=False)
    savefig(fig, "Hinh_1_3_ti_le_vo_no_theo_han_muc")
    out["limit_rate"] = gl

    # ---------- Hình 1.4: ma trận tương quan ----------
    cols = ["LIMIT_BAL", "AGE"] + PAY_COLS + BILL_COLS + PAYAMT_COLS + [TARGET]
    corr = tr[cols].corr()          # chỉ tính trên tập huấn luyện
    fig, ax = plt.subplots(figsize=(8.2, 7))
    im = ax.imshow(corr.values, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols)), cols, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Hệ số tương quan Pearson")
    savefig(fig, "Hinh_1_4_ma_tran_tuong_quan")
    savetab(corr.reset_index(), "Bang_1_7_tuong_quan_tap_huan_luyen", floatfmt=3)
    out["corr_bill"] = corr.loc[BILL_COLS, BILL_COLS].values[np.triu_indices(6, 1)]
    out["corr_target"] = corr[TARGET].drop(TARGET).sort_values()

    # ---------- Hình 1.5: tỉ lệ vỡ nợ theo nhóm tuổi ----------
    age_bins = [20, 25, 30, 35, 40, 45, 50, 55, 60, 80]
    a = pd.cut(df["AGE"], age_bins)
    g = df.groupby(a, observed=True)[TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    labels = [f"{int(iv.left) + 1}-{int(iv.right)}" for iv in g.index]
    ax.plot(labels, 100 * g["mean"], marker="o", color=C[0], ms=7)
    for x, (m, n) in zip(labels, g.values):
        ax.text(x, 100 * m + 0.8, f"n={int(n)}", ha="center", fontsize=8, color=GRAY)
    ax.set_xlabel("Nhóm tuổi (năm)")
    ax.set_ylabel("Tỉ lệ vỡ nợ (%)")
    ax.set_ylim(15, 35)
    savefig(fig, "Hinh_1_5_ti_le_vo_no_theo_tuoi")
    out["age_rate"] = g

    # ---------- Hình 1.6: ngoại lai của BILL_AMT1 và PAY_AMT1 ----------
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, col, name in [(axes[0], "BILL_AMT1", "Dư nợ sao kê tháng 9 (BILL_AMT1)"),
                          (axes[1], "PAY_AMT1", "Số tiền trả tháng 9 (PAY_AMT1)")]:
        x = df[col] / 1000
        ax.boxplot([x[df[TARGET] == 0], x[df[TARGET] == 1]], tick_labels=["Không vỡ nợ", "Vỡ nợ"],
                   widths=0.5, flierprops=dict(marker="o", ms=2, alpha=0.3, mec=GRAY),
                   medianprops=dict(color=C[1], lw=2))
        q99 = tr[col].quantile(0.995) / 1000
        ax.axhline(q99, color=C[2], lw=1, ls="--")
        ax.text(2.45, q99, "P99,5 (huấn luyện)", color=C[2], fontsize=8, va="bottom", ha="right")
        ax.set_ylabel("Nghìn NT$")
        ax.set_title(name, fontsize=9)
        ax.grid(axis="x", visible=False)
    savefig(fig, "Hinh_1_6_ngoai_lai_BILL_PAY")

    out["n_clean"] = len(df)
    out["n_raw"] = len(raw)
    out["default_rate"] = df[TARGET].mean()
    out["skew"] = desc["skew"]
    out["limit_median"] = df.groupby(TARGET)["LIMIT_BAL"].median()
    return out


if __name__ == "__main__":
    o = run_eda()
    print(o["sizes"].to_string(index=False))
    print(o["pay_check"].round(3).to_string(index=False))
    print(o["timing"].round(4).to_string(index=False))
    print("corr target:\n", o["corr_target"].round(3).to_string())
    print("corr between BILL months: min %.3f max %.3f" % (o["corr_bill"].min(), o["corr_bill"].max()))
    print(o["age_rate"].round(3))
    print(o["limit_median"]); print(o["limit_rate"].round(3))
    print(o["skew"].round(2).to_string())
