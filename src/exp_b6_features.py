"""Thí nghiệm khối B6 - phân tích, xây dựng, giảm chiều và chọn đặc trưng (Chương 3 của báo cáo)."""
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import TARGET, SEED, BILL_COLS, PAYAMT_COLS, PAY_COLS
from data_prep import get_data
from features import (add_features, Preprocessor, make_sets, fisher_score, iv_table, NEW_FEATURES,
                      BASE_NUM, BASE_CAT, NEW_NUM, PCA_np, LDA_np)
from optim_linear import train_logreg, predict_proba
from mlp import MLP, train_mlp
from evaluate import bootstrap_auc
from plotstyle import plt, C, GRAY, savefig, savetab

SCALE = {"LIMIT_BAL": "tỉ lệ", "AGE": "tỉ lệ", "SEX": "định danh", "EDUCATION": "định danh",
         "MARRIAGE": "định danh"}
SCALE.update({c: "thứ bậc" for c in PAY_COLS})
SCALE.update({c: "khoảng" for c in BILL_COLS})
SCALE.update({c: "tỉ lệ" for c in PAYAMT_COLS})


def fit_logreg(Xtr, ytr, lam):
    w, _ = train_logreg(Xtr, ytr, "gd", eta=0.4, epochs=1500, lam=lam, momentum=True, log_every=1500)
    return w


def fit_mlp(Xtr, ytr, Xva, yva, seed, lam=1e-3):
    m = MLP([Xtr.shape[1], 32, 16, 1], "relu", "he", lam=lam, seed=seed)
    train_mlp(m, Xtr, ytr, Xva, yva, opt="momentum", eta=0.01, epochs=100, batch=128, patience=10, seed=seed)
    return m


def run(verbose=True, lam=1e-3):
    tr, va, te = get_data()
    ytr, yva = tr[TARGET].values, va[TARGET].values
    trf = add_features(tr)
    out = {}

    # ------------------------------------------------ B6.1: phân tích đặc trưng gốc
    iv = iv_table(trf, BASE_NUM + BASE_CAT + NEW_NUM, ytr).set_index("Biến")
    pp = Preprocessor(BASE_NUM + NEW_NUM).fit(trf)
    Xz = pp.transform(trf)
    fis = {c: fisher_score(Xz[:, i], ytr) for i, c in enumerate(pp.names_)}
    for c in BASE_CAT:                    # Fisher cho biến định danh: dùng tỉ lệ vỡ nợ theo mức (mã hóa mục tiêu)
        rate = trf.groupby(c)[TARGET].mean()
        fis[c] = fisher_score(trf[c].map(rate).values, ytr)
    rows = [(c, SCALE[c], fis[c], iv.loc[c, "IV"]) for c in BASE_NUM + BASE_CAT]
    orig = pd.DataFrame(rows, columns=["Biến", "Thang đo", "Fisher", "IV"]).sort_values("IV", ascending=False)
    orig["Hạng IV"] = np.arange(1, len(orig) + 1)
    savetab(orig, "Bang_3_1_xep_hang_dac_trung_goc", floatfmt=4)
    out["orig"] = orig

    corr = pd.DataFrame(Xz, columns=pp.names_).corr()
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(pp.names_) for b in pp.names_[i + 1:]
             if abs(corr.loc[a, b]) >= 0.8]
    red = pd.DataFrame(pairs, columns=["Biến 1", "Biến 2", "Tương quan"]).sort_values("Tương quan", ascending=False)
    savetab(red, "Bang_3_2_cap_du_thua", floatfmt=3)
    out["red"] = red

    fig, ax = plt.subplots(figsize=(7, 3.6))
    o = orig.sort_values("IV")
    ax.barh(o["Biến"], o["IV"], color=C[0], height=0.6)
    for x in (0.02, 0.1, 0.3):
        ax.axvline(x, color=GRAY, lw=0.8, ls="--")
    top_y = len(o) - 0.3
    for x, t in ((0.02, "0,02"), (0.1, "0,1"), (0.3, "0,3")):
        ax.text(x + 0.005, top_y, t, color=GRAY, fontsize=7, ha="left", va="bottom")
    ax.set_xlabel("Information Value (IV), tập huấn luyện")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", visible=False)
    savefig(fig, "Hinh_3_1_IV_dac_trung_goc")

    # ------------------------------------------------ B6.2: đặc trưng mới
    rows = []
    for c, (formula, meaning, src) in NEW_FEATURES.items():
        rows.append((c, formula, meaning, src, fis[src], fis[c], iv.loc[src, "IV"], iv.loc[c, "IV"]))
    new = pd.DataFrame(rows, columns=["Đặc trưng mới", "Công thức", "Ý nghĩa", "Biến gốc so sánh",
                                      "Fisher gốc", "Fisher mới", "IV gốc", "IV mới"])
    savetab(new, "Bang_3_3_dac_trung_moi", floatfmt=4)
    out["new"] = new

    # ------------------------------------------------ B6.3: PCA tự cài đặt, đối chiếu sklearn
    pca_res = {}
    rows = []
    for name, cols, logt in [("BILL_AMT1-6", BILL_COLS, False), ("PAY_AMT1-6", PAYAMT_COLS, True)]:
        df_ = trf[cols].copy()
        if logt:                                   # PAY_AMT lệch phải rất mạnh -> log(1 + x) trước
            df_ = np.log1p(df_)
        X = Preprocessor(cols).fit_transform(df_)
        p = PCA_np().fit(X)
        sk = PCA().fit(X)
        diff = np.abs(p.explained_variance_ - sk.explained_variance_).max()
        pca_res[name] = (p, X)
        for k in range(6):
            rows.append((name, k + 1, p.explained_variance_[k], sk.explained_variance_[k],
                         p.explained_variance_ratio_[k], p.explained_variance_ratio_[:k + 1].sum(),
                         p.reconstruction_error(X, k + 1)))
        out[f"pca_diff_{name}"] = diff
    pca_tab = pd.DataFrame(rows, columns=["Nhóm biến", "k", "Trị riêng (tự cài)", "Trị riêng (sklearn)",
                                          "Tỉ lệ phương sai", "Tích lũy", "Sai số tái tạo (k thành phần)"])
    savetab(pca_tab, "Bang_3_4_PCA_BILL_PAYAMT", floatfmt=8)
    out["pca_tab"] = pca_tab
    load = pd.DataFrame({f"{n} PC{j + 1}": pca_res[n][0].components_[j] for n in pca_res for j in range(2)},
                        index=[f"tháng {m}" for m in (9, 8, 7, 6, 5, 4)])
    savetab(load.reset_index().rename(columns={"index": "Tháng"}), "Bang_3_5_he_so_tai_PCA", floatfmt=4)
    out["load"] = load

    # PCA trên toàn bộ đặc trưng (gốc + mới, đã chuẩn hóa) -> chọn k
    Xtr, Xva, Xte, names = make_sets(tr, va, te, "full")
    pf = PCA_np().fit(Xtr)
    skf = PCA().fit(Xtr)
    out["pca_diff_full"] = np.abs(pf.explained_variance_ - skf.explained_variance_).max()
    cum = np.cumsum(pf.explained_variance_ratio_)
    k90 = int(np.searchsorted(cum, 0.90) + 1)
    out["k90"], out["cum_full"] = k90, cum
    loadf = pd.DataFrame(pf.components_[:3].T, index=names, columns=["PC1", "PC2", "PC3"])
    savetab(loadf.reset_index().rename(columns={"index": "Đặc trưng"}), "Bang_3_6_he_so_tai_PCA_toan_bo", floatfmt=4)
    out["loadf"] = loadf

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (name, (p, X)) in zip(axes[:2], pca_res.items()):
        k = np.arange(1, 7)
        ax.bar(k, 100 * p.explained_variance_ratio_, color=C[0], width=0.6, label="từng thành phần")
        ax.plot(k, 100 * np.cumsum(p.explained_variance_ratio_), color=C[1], marker="o", label="tích lũy")
        ax.set_title(f"PCA trên {name}", fontsize=9)
        ax.set_xlabel("Thành phần chính k")
        ax.set_ylabel("Phương sai giải thích (%)")
        ax.set_ylim(0, 105)
    axes[0].legend(fontsize=8, loc="center right")
    k = np.arange(1, len(cum) + 1)
    axes[2].bar(k, 100 * pf.explained_variance_ratio_, color=C[0], width=0.7)
    axes[2].plot(k, 100 * cum, color=C[1], marker="o", ms=3)
    axes[2].axhline(90, color=GRAY, ls="--", lw=1)
    axes[2].axvline(k90, color=GRAY, ls=":", lw=1)
    axes[2].text(k90 + 0.5, 50, f"k = {k90}\n(≥ 90%)", fontsize=8, color=GRAY)
    axes[2].set_title(f"PCA trên {len(names)} đặc trưng (gốc + mới)", fontsize=9)
    axes[2].set_xlabel("Thành phần chính k")
    axes[2].set_ylim(0, 105)
    savefig(fig, "Hinh_3_2_PCA_phuong_sai_giai_thich")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    months = [9, 8, 7, 6, 5, 4]
    for ax, name in zip(axes, pca_res):
        p = pca_res[name][0]
        for j in range(2):
            ax.plot(months, p.components_[j], marker="o", color=C[j], label=f"PC{j + 1}")
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.invert_xaxis()
        ax.set_title(f"Hệ số tải - {name}", fontsize=9)
        ax.set_xlabel("Tháng (năm 2005)")
    axes[0].set_ylabel("Hệ số tải")
    axes[0].legend(fontsize=8)
    savefig(fig, "Hinh_3_3_he_so_tai_PCA")

    # ------------------------------------------------ B6.4: LDA tự cài đặt
    lda = LDA_np(reg=0.0).fit(Xtr, ytr)
    sk_lda = LinearDiscriminantAnalysis(solver="eigen").fit(Xtr, ytr)
    wsk = sk_lda.coef_.ravel() / np.linalg.norm(sk_lda.coef_)
    auc_lda = roc_auc_score(yva, lda.transform(Xva))
    lda_tab = pd.DataFrame([
        ("cos(w từ eigh(S_B, S_W), w = S_W^-1(m1 − m0))", lda.cos_check_),
        ("cos(w tự cài, w sklearn LDA)", float(abs(lda.w_ @ wsk))),
        ("Trị riêng tổng quát lớn nhất λ1", lda.eig_),
        ("AUC kiểm định của điểm chiếu LDA", auc_lda),
        ("AUC kiểm định của sklearn LDA", roc_auc_score(yva, sk_lda.decision_function(Xva))),
    ], columns=["Đại lượng", "Giá trị"])
    savetab(lda_tab, "Bang_3_7_LDA", floatfmt=6)
    top = pd.Series(lda.w_, index=names).sort_values(key=np.abs, ascending=False).head(8)
    out["lda_tab"], out["lda_top"], out["lda"] = lda_tab, top, lda
    fig, ax = plt.subplots(figsize=(6, 3.2))
    zv = lda.transform(Xva)
    bins = np.linspace(np.percentile(zv, 0.5), np.percentile(zv, 99.5), 50)
    for lab, col, nm in [(0, C[0], "không vỡ nợ"), (1, C[1], "vỡ nợ")]:
        ax.hist(zv[yva == lab], bins=bins, density=True, histtype="step", lw=2, color=col, label=nm)
    ax.set_xlabel("Giá trị chiếu LDA  z = wᵀx (tập kiểm định)")
    ax.set_ylabel("Mật độ")
    ax.legend(fontsize=8)
    savefig(fig, "Hinh_3_4_LDA_chieu_1_chieu")

    # ------------------------------------------------ B6.4: chọn đặc trưng theo ba họ (chỉ tập huấn luyện)
    feat_iv = iv.reindex([n for n in names if n in iv.index])["IV"]
    # (a) lọc: IV >= 0,1, rồi bỏ biến có |tương quan| >= 0,9 với biến IV cao hơn đã giữ
    filt = []
    for c in feat_iv.sort_values(ascending=False).index:
        if feat_iv[c] < 0.1:
            break
        if all(abs(corr.loc[c, k]) < 0.9 for k in filt if c in corr and k in corr):
            filt.append(c)
    # (b) bọc: SFS tiến, hồi quy logistic, AUC kiểm định chéo 3-fold trên tập huấn luyện
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    base_lr = LogisticRegression(C=1.0 / (len(ytr) * lam), max_iter=2000)
    t0 = time.time()
    sfs = SequentialFeatureSelector(base_lr, n_features_to_select="auto", tol=5e-4, direction="forward",
                                    scoring="roc_auc", cv=cv, n_jobs=1).fit(Xtr, ytr)
    wrap = [n for n, k in zip(names, sfs.get_support()) if k]
    out["sfs_time"] = time.time() - t0
    # (c) nhúng: hồi quy logistic L1, chọn C bằng kiểm định chéo trên tập huấn luyện
    best_c, best_s = None, -1
    for Cc in [0.003, 0.01, 0.03, 0.1, 1.0]:
        from sklearn.model_selection import cross_val_score
        s = cross_val_score(LogisticRegression(l1_ratio=1.0, C=Cc, solver="liblinear", max_iter=2000),
                            Xtr, ytr, cv=cv, scoring="roc_auc").mean()
        if s > best_s + 5e-4:
            best_c, best_s = Cc, s
    l1 = LogisticRegression(l1_ratio=1.0, C=best_c, solver="liblinear", max_iter=2000).fit(Xtr, ytr)
    emb = [n for n, w in zip(names, l1.coef_.ravel()) if abs(w) > 1e-6]
    out["l1_C"] = best_c
    sel_tab = pd.DataFrame([("Lọc (IV ≥ 0,1, bỏ |ρ| ≥ 0,9)", len(filt), ", ".join(filt)),
                            (f"Bọc (SFS tiến, logistic, AUC CV-3)", len(wrap), ", ".join(wrap)),
                            (f"Nhúng (logistic L1, C = {best_c:g})", len(emb), ", ".join(emb))],
                           columns=["Họ phương pháp", "Số đặc trưng giữ lại", "Danh sách"])
    savetab(sel_tab, "Bang_3_8_chon_dac_trung")
    out["sel"] = {"filter": filt, "wrapper": wrap, "embedded": emb}
    out["sel_tab"] = sel_tab

    # ------------------------------------------------ B6.5: so sánh cùng mô hình trên các bộ đặc trưng
    Xb_tr, Xb_va, _, names_b = make_sets(tr, va, te, "base")
    Ztr, Zva = pf.transform(Xtr, k90), pf.transform(Xva, k90)
    zs = Ztr.std(0)
    Ztr, Zva = Ztr / zs, Zva / zs
    idx_w = [names.index(n) for n in wrap]
    sets = {"(i) Gốc": (Xb_tr, Xb_va), "(ii) Gốc + mới": (Xtr, Xva),
            f"(iii) PCA k = {k90}": (Ztr, Zva), f"(iv) Chọn SFS ({len(wrap)})": (Xtr[:, idx_w], Xva[:, idx_w])}
    rows = []
    preds = {}
    for name, (A, B) in sets.items():
        w = fit_logreg(A, ytr.astype(float), lam)
        p = predict_proba(w, B)
        lo, hi, _ = bootstrap_auc(yva, p)
        aucs = [roc_auc_score(yva, fit_mlp(A, ytr.astype(float), B, yva.astype(float), s).predict_proba(B))
                for s in (SEED, SEED + 1, SEED + 2)]
        rows.append((name, A.shape[1], roc_auc_score(yva, p), lo, hi, np.mean(aucs), np.std(aucs)))
        preds[name] = p
    cmp_ = pd.DataFrame(rows, columns=["Bộ đặc trưng", "Số chiều", "Logistic AUC kiểm định", "CI95 thấp",
                                       "CI95 cao", "MLP AUC (TB 3 hạt giống)", "MLP ĐLC"])
    savetab(cmp_, "Bang_3_9_so_sanh_bo_dac_trung", floatfmt=4)
    out["cmp"] = cmp_

    # đường cong học: AUC theo cỡ tập huấn luyện (hiện tượng Hughes)
    rng = np.random.default_rng(SEED)
    sizes = [200, 500, 1000, 2000, 5000, len(ytr)]
    curves = {k: [] for k in ["(i) Gốc", "(ii) Gốc + mới", f"(iv) Chọn SFS ({len(wrap)})"]}
    for n in sizes:
        res = {k: [] for k in curves}
        for r in range(5 if n < len(ytr) else 1):
            sub = rng.choice(len(ytr), n, replace=False) if n < len(ytr) else np.arange(len(ytr))
            if ytr[sub].min() == ytr[sub].max():
                continue
            for k in curves:
                A, B = sets[k]
                w = fit_logreg(A[sub], ytr[sub].astype(float), lam)
                res[k].append(roc_auc_score(yva, predict_proba(w, B)))
        for k in curves:
            curves[k].append((np.mean(res[k]), np.std(res[k])))
    lc = pd.DataFrame({k: [f"{m:.4f} ± {s:.4f}" for m, s in v] for k, v in curves.items()}, index=sizes)
    savetab(lc.reset_index().rename(columns={"index": "Cỡ tập huấn luyện"}), "Bang_3_10_duong_cong_hoc")
    out["lc"] = lc
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for j, (k, v) in enumerate(curves.items()):
        m = np.array([a for a, _ in v])
        s = np.array([b for _, b in v])
        ax.plot(sizes, m, marker="o", color=C[j], label=f"{k} - {sets[k][0].shape[1]} chiều")
        ax.fill_between(sizes, m - s, m + s, color=C[j], alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("Số mẫu huấn luyện (thang log)")
    ax.set_ylabel("AUC kiểm định (logistic)")
    ax.legend(fontsize=8)
    savefig(fig, "Hinh_3_5_duong_cong_hoc_Hughes")

    if verbose:
        for k in ["orig", "red", "new", "pca_tab", "lda_tab", "sel_tab", "cmp", "lc"]:
            print(out[k].to_string(index=False) if hasattr(out[k], "to_string") else out[k])
        print(out["load"].round(3).to_string())
        print("k90", k90, "pca diffs", out["pca_diff_BILL_AMT1-6"], out["pca_diff_PAY_AMT1-6"], out["pca_diff_full"])
        print("lda top\n", top.round(3).to_string())
        print("sfs time", out["sfs_time"], "L1 C", best_c)
        print(loadf.round(3).sort_values("PC1").to_string())
    return out


if __name__ == "__main__":
    t = time.time()
    run()
    print("time", time.time() - t)
