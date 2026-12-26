"""Yêu cầu riêng R1-R4 (khối B8) và đánh giá tổng hợp trên tập kiểm tra (khối B9) - Chương 6.

Tập kiểm tra chỉ được dùng ở đây, MỘT lần, với các mô hình và ngưỡng đã chốt trên tập kiểm định.
"""
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from config import TARGET, SEED, CACHE_DIR, C_FN, C_FP
from data_prep import get_data
from features import add_features, make_sets, make_binner, LDA_np
from optim_linear import train_logreg, predict_proba, add_bias, sigmoid
from perceptron import score as pla_score
from mlp import MLP, train_mlp
from evaluate import (metrics, cost, best_threshold, bootstrap_auc, paired_bootstrap, delong_test, ssm,
                      reliability)
from plotstyle import plt, C, GRAY, savefig, savetab

# 11 biến được phân nhóm WoE (gồm 6 biến tự xây dựng); biến nào có hệ số sai dấu
# (beta >= -0,01, do đa cộng tuyến với biến khác) bị loại khỏi thẻ điểm rồi huấn luyện lại.
WOE_VARS = ["PAY_0", "PAY_2", "N_LATE", "LOG_PAYAMT_MEAN", "LIMIT_BAL", "UTIL_MEAN", "PAY_RATIO1",
            "BILL_SLOPE", "N_PAIDFULL", "AGE", "EDUCATION"]
FACTOR = 20 / np.log(2)
OFFSET = 600 - FACTOR * np.log(50)


def load_mlp():
    with open(CACHE_DIR / "mlp_final.pkl", "rb") as f:
        d = pickle.load(f)
    m = MLP(d["sizes"], "relu", "he", lam=d["lam"])
    m.set_params(d["params"])
    return m


def mlp_logit_grad(m, X):
    """Gradient của logit z(L) theo đầu vào x (dùng cho giải thích gradient × đầu vào)."""
    _, cache = m.forward(X)
    G = np.ones((len(X), 1))
    for l in range(len(m.W) - 1, -1, -1):
        G = G @ m.W[l]
        if l > 0:
            Z, A = cache[l - 1]
            G = G * m.df(Z, A)
    return G


def run(verbose=True, lam=1e-3):
    tr, va, te = get_data()
    ytr, yva, yte = (d[TARGET].values for d in (tr, va, te))
    trf, vaf, tef = (add_features(d) for d in (tr, va, te))
    Xtr, Xva, Xte, names = make_sets(tr, va, te, "full")
    Xbtr, Xbva, Xbte, names_b = make_sets(tr, va, te, "base")
    out = {}

    # ================================================= R1: WoE / IV và thẻ điểm
    binners = {c: make_binner(c).fit(trf[c].values, ytr) for c in WOE_VARS}
    woe_tabs = []
    mono = []
    for c, b in binners.items():
        t = b.table()
        woe_tabs.append(t)
        d = np.diff(b.woe_)
        is_mono = bool(np.all(d >= 0) or np.all(d <= 0))
        mono.append((c, b.n_groups, b.iv_, "có" if is_mono else "không", b.kind))
    woe_all = pd.concat(woe_tabs, ignore_index=True)
    savetab(woe_all, "Bang_6_1_WoE_cac_bien", floatfmt=4)
    ivs = pd.DataFrame(mono, columns=["Biến", "Số nhóm", "IV", "WoE đơn điệu", "Kiểu phân nhóm"])
    savetab(ivs, "Bang_6_2_IV_the_diem", floatfmt=4)
    out["woe_all"], out["ivs"] = woe_all, ivs

    lam_w = 1e-4
    SCORE_VARS = list(WOE_VARS)
    dropped = []
    while True:
        W_tr = np.column_stack([binners[c].transform(trf[c].values) for c in SCORE_VARS])
        w_woe, h = train_logreg(W_tr, ytr.astype(float), "gd", eta=0.5, epochs=3000, lam=lam_w,
                                momentum=True, log_every=3000)
        bad = [(w_woe[j], c) for j, c in enumerate(SCORE_VARS) if w_woe[j] >= -0.01]
        if not bad:
            break
        worst = max(bad)[1]                      # loại biến có hệ số "sai dấu" nhất, lặp lại
        dropped.append((worst, float(max(bad)[0])))
        SCORE_VARS.remove(worst)
    out["score_vars"], out["dropped"] = SCORE_VARS, dropped
    W_va = np.column_stack([binners[c].transform(vaf[c].values) for c in SCORE_VARS])
    W_te = np.column_stack([binners[c].transform(tef[c].values) for c in SCORE_VARS])
    beta, b0 = w_woe[:-1], w_woe[-1]
    m = len(SCORE_VARS)
    pts_rows = []
    points = {}
    for j, c in enumerate(SCORE_VARS):
        pts = -FACTOR * beta[j] * binners[c].woe_ + (OFFSET - FACTOR * b0) / m
        points[c] = pts
        for lab, woe, p in zip(binners[c].labels(), binners[c].woe_, pts):
            pts_rows.append((c, beta[j], lab, woe, p))
    pts_tab = pd.DataFrame(pts_rows, columns=["Biến", "Hệ số β", "Nhóm", "WoE", "Điểm"])
    savetab(pts_tab, "Bang_6_3_bang_diem_thanh_phan", floatfmt=3)
    out["pts_tab"], out["beta"], out["b0"] = pts_tab, beta, b0

    def card_score(df_):
        comp = np.column_stack([points[c][binners[c]._codes(df_[c].values)] for c in SCORE_VARS])
        return comp, comp.sum(axis=1)

    comp_te, sc_te = card_score(tef)
    logit_te = add_bias(W_te) @ w_woe
    sc_model = OFFSET + FACTOR * (-logit_te)                   # ln(odds tốt/xấu) = -logit
    out["card_max_diff"] = float(np.abs(sc_model - sc_te).max())
    pd_card_va = predict_proba(w_woe, W_va)
    pd_card_te = predict_proba(w_woe, W_te)
    # minh họa 3 khách hàng của tập kiểm tra: điểm thấp, trung vị, cao
    order = np.argsort(sc_te)
    pick = [order[int(q * (len(order) - 1))] for q in (0.02, 0.5, 0.98)]
    demo = []
    for i in pick:
        row = {"ID": int(te.index[i])}
        for j, c in enumerate(SCORE_VARS):
            row[c] = f"{tef[c].values[i]:.4g} → {comp_te[i, j]:.1f}"
        row["Tổng điểm"] = round(sc_te[i], 2)
        row["Điểm từ mô hình"] = round(sc_model[i], 2)
        row["PD"] = round(pd_card_te[i], 4)
        row["Thực tế"] = int(yte[i])
        demo.append(row)
    demo = pd.DataFrame(demo).T.reset_index()
    savetab(demo, "Bang_6_4_cham_diem_minh_hoa")
    out["demo"] = demo
    out["card_auc_va"] = roc_auc_score(yva, pd_card_va)

    # ================================================= mô hình cuối (đã chốt trên tập kiểm định)
    w_base, _ = train_logreg(Xbtr, ytr.astype(float), "gd", eta=0.4, epochs=1500, lam=lam, momentum=True,
                             log_every=1500)
    w_full = np.load(CACHE_DIR / "w_logreg_full.npy")
    w_poc = np.load(CACHE_DIR / "w_pocket_full.npy")
    mlp = load_mlp()
    lda = LDA_np().fit(Xtr, ytr)
    rng = np.random.default_rng(SEED)
    models = {
        "Cơ sở: đoán lớp đông nhất": (np.zeros(len(yva)), np.zeros(len(yte)), "const"),
        "Cơ sở: điểm ngẫu nhiên": (rng.random(len(yva)), rng.random(len(yte)), "score"),
        "Logistic GD - biến gốc": (predict_proba(w_base, Xbva), predict_proba(w_base, Xbte), "prob"),
        "Logistic GD - gốc + mới": (predict_proba(w_full, Xva), predict_proba(w_full, Xte), "prob"),
        "Thẻ điểm (logistic trên WoE)": (pd_card_va, pd_card_te, "prob"),
        "Perceptron Pocket": (pla_score(w_poc, Xva), pla_score(w_poc, Xte), "score"),
        "LDA (Fisher)": (lda.transform(Xva), lda.transform(Xte), "score"),
        "MLP tự cài đặt": (mlp.predict_proba(Xva), mlp.predict_proba(Xte), "prob"),
    }

    # ================================================= R3: ngưỡng theo chi phí (chọn trên kiểm định)
    tau_star = C_FP / (C_FP + C_FN)
    rows, thr = [], {}
    for name in ["Logistic GD - gốc + mới", "Thẻ điểm (logistic trên WoE)", "MLP tự cài đặt"]:
        pv, pt, _ = models[name]
        tau_emp, grid, costs = best_threshold(yva, pv)
        thr[name] = tau_emp
        for lab, tau in [("τ* = 1/6 (lý thuyết)", tau_star), ("τ tối ưu trên kiểm định", tau_emp), ("τ = 0,5", 0.5)]:
            cv_, fn_v, fp_v = cost(yva, pv, tau)
            ct, fn_t, fp_t = cost(yte, pt, tau)
            rows.append((name, lab, tau, cv_, ct, fn_t, fp_t, np.mean(pt >= tau)))
    r3 = pd.DataFrame(rows, columns=["Mô hình", "Ngưỡng", "τ", "Chi phí kiểm định", "Chi phí kiểm tra",
                                     "FN kiểm tra", "FP kiểm tra", "Tỉ lệ can thiệp (kiểm tra)"])
    savetab(r3, "Bang_6_7_chi_phi_nguong", floatfmt=4)
    out["r3"], out["thr"] = r3, thr

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, name in enumerate(["Logistic GD - gốc + mới", "Thẻ điểm (logistic trên WoE)", "MLP tự cài đặt"]):
        pv, pt, _ = models[name]
        taus = np.linspace(0.02, 0.8, 200)
        axes[0].plot(taus, [cost(yva, pv, t)[0] / len(yva) for t in taus], color=C[k], label=name)
        o = np.argsort(-pt)
        inter = np.arange(1, len(pt) + 1) / len(pt)
        missed = 1 - np.cumsum(yte[o]) / yte.sum()
        axes[1].plot(100 * inter, 100 * missed, color=C[k], label=name)
        f_star = np.mean(pt >= tau_star)
        axes[1].plot(100 * f_star, 100 * (1 - yte[pt >= tau_star].sum() / yte.sum()), "o", color=C[k], ms=7)
    axes[0].axvline(tau_star, color=GRAY, ls="--", lw=1)
    axes[0].text(tau_star + 0.01, axes[0].get_ylim()[1] * 0.95, "τ* = 1/6", color=GRAY, fontsize=8, va="top")
    axes[0].set_xlabel("Ngưỡng τ (can thiệp nếu PD ≥ τ)")
    axes[0].set_ylabel("Chi phí trung bình / khách (kiểm định)")
    axes[0].legend(fontsize=7)
    axes[1].plot([0, 100], [100, 0], color=GRAY, lw=1, ls=":")
    axes[1].set_xlabel("Tỉ lệ khách hàng bị can thiệp (%)")
    axes[1].set_ylabel("Tỉ lệ vỡ nợ bị bỏ sót (%)")
    axes[1].set_title("Đường chiến lược trên tập kiểm tra (chấm: τ* = 1/6)", fontsize=9)
    savefig(fig, "Hinh_6_3_chi_phi_va_duong_chien_luoc")

    # ================================================= B9.1: bảng tổng hợp trên tập kiểm tra
    rows, boot = [], {}
    for name, (pv, pt, kind) in models.items():
        if kind == "const":
            rows.append((name, 0.5, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, np.nan,
                         cost(yte, np.zeros(len(yte)), 0.5)[0], "-"))
            continue
        mt = metrics(yte, pt, prob=(kind == "prob"))
        lo, hi, bs = bootstrap_auc(yte, pt)
        boot[name] = bs
        if kind == "prob":
            tau = thr.get(name, best_threshold(yva, pv)[0])
        else:
            tau = best_threshold(yva, pv)[0]                 # ngưỡng của điểm chọn trên kiểm định
        rows.append((name, mt["AUC"], mt["Gini"], mt["KS"], lo, hi, mt.get("LogLoss", np.nan),
                     mt.get("Brier", np.nan), roc_auc_score(yva, pv), cost(yte, pt, tau)[0], f"{tau:.4f}"))
    final = pd.DataFrame(rows, columns=["Mô hình", "AUC", "Gini", "KS", "AUC CI95 thấp", "AUC CI95 cao",
                                        "LogLoss", "Brier", "AUC kiểm định", "Chi phí (5·FN + FP)",
                                        "τ (chọn trên kiểm định)"])
    savetab(final, "Bang_6_9_tong_hop_tap_kiem_tra", floatfmt=4)
    out["final"] = final

    p_mlp_t, p_log_t = models["MLP tự cài đặt"][1], models["Logistic GD - gốc + mới"][1]
    pb = paired_bootstrap(yte, p_mlp_t, p_log_t)
    dl = delong_test(yte, p_mlp_t, p_log_t)
    pb2 = paired_bootstrap(yte, p_log_t, models["Logistic GD - biến gốc"][1])
    dl2 = delong_test(yte, p_log_t, models["Logistic GD - biến gốc"][1])
    pb3 = paired_bootstrap(yte, p_mlp_t, models["Thẻ điểm (logistic trên WoE)"][1])
    dl3 = delong_test(yte, p_mlp_t, models["Thẻ điểm (logistic trên WoE)"][1])
    test_tab = pd.DataFrame([
        ("MLP − Logistic (gốc + mới)", pb[0], pb[1], pb[2], pb[3], dl[2], dl[3]),
        ("Logistic (gốc + mới) − Logistic (gốc)", pb2[0], pb2[1], pb2[2], pb2[3], dl2[2], dl2[3]),
        ("MLP − Thẻ điểm WoE", pb3[0], pb3[1], pb3[2], pb3[3], dl3[2], dl3[3]),
    ], columns=["So sánh", "Hiệu AUC", "CI95 thấp (bootstrap ghép cặp)", "CI95 cao", "p (bootstrap)",
                "z DeLong", "p DeLong"])
    savetab(test_tab, "Bang_6_10_kiem_dinh_ghep_cap", floatfmt=4)
    out["test_tab"] = test_tab

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    show = ["Logistic GD - biến gốc", "Logistic GD - gốc + mới", "Thẻ điểm (logistic trên WoE)",
            "Perceptron Pocket", "MLP tự cài đặt"]
    for k, name in enumerate(show):
        fpr, tpr, _ = roc_curve(yte, models[name][1])
        ax.plot(fpr, tpr, color=C[k], lw=1.6,
                label=f"{name} (AUC {roc_auc_score(yte, models[name][1]):.3f})".replace(".", ","))
    ax.plot([0, 1], [0, 1], color=GRAY, ls=":", lw=1)
    ax.set_xlabel("Tỉ lệ dương tính giả (FPR)")
    ax.set_ylabel("Tỉ lệ dương tính thật (TPR)")
    ax.legend(fontsize=7, loc="lower right")
    savefig(fig, "Hinh_6_4_ROC_tap_kiem_tra")

    # ================================================= R2: độ chính xác của PD (SSM, độ tin cậy, Brier)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for k, name in enumerate(["Logistic GD - gốc + mới", "Thẻ điểm (logistic trên WoE)", "MLP tự cài đặt"]):
        pt = models[name][1]
        r, pred, real = ssm(yte, pt, n=50)
        rows.append((name, r["R2"], r["A"], r["B"], metrics(yte, pt)["Brier"]))
        ax = axes[k]
        ax.scatter(pred, real, s=3, color=C[k], alpha=0.35, lw=0)
        xx = np.linspace(0, 1, 50)
        ax.plot(xx, r["A"] + r["B"] * xx, color="#191919", lw=1.2,
                label=f"y = {r['A']:.3f} + {r['B']:.3f}x, R² = {r['R2']:.3f}".replace(".", ","))
        ax.plot([0, 1], [0, 1], color=GRAY, ls=":", lw=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("PD dự báo")
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("PD 'thực' (SSM, n = 50)")
    savefig(fig, "Hinh_6_1_SSM")
    r2 = pd.DataFrame(rows, columns=["Mô hình", "R²", "Hệ số chặn A", "Hệ số góc B", "Brier"])
    savetab(r2, "Bang_6_5_SSM", floatfmt=4)
    out["r2"] = r2

    fig, ax = plt.subplots(figsize=(5, 4.2))
    for k, name in enumerate(["Logistic GD - gốc + mới", "Thẻ điểm (logistic trên WoE)", "MLP tự cài đặt"]):
        mp, my = reliability(yte, models[name][1], 10)
        ax.plot(mp, my, marker="o", ms=5, color=C[k], label=name)
    ax.plot([0, 1], [0, 1], color=GRAY, ls=":", lw=1, label="hiệu chỉnh hoàn hảo")
    ax.set_xlabel("PD dự báo trung bình (nhóm thập phân vị)")
    ax.set_ylabel("Tỉ lệ vỡ nợ thực tế")
    ax.legend(fontsize=7)
    savefig(fig, "Hinh_6_2_bieu_do_do_tin_cay")

    # ================================================= R4a: giải thích 5 khách rủi ro cao nhất
    p_mlp = models["MLP tự cài đặt"][1]
    top5 = np.argsort(-p_mlp)[:5]
    best_pts = {c: points[c].max() for c in SCORE_VARS}
    G = mlp_logit_grad(mlp, Xte[top5])
    gxi = G * Xte[top5]                                 # gradient × đầu vào (gốc = trung bình huấn luyện)
    rows = []
    for r_, i in enumerate(top5):
        lost = {c: best_pts[c] - comp_te[i, j] for j, c in enumerate(SCORE_VARS)}
        card_reasons = sorted(lost, key=lost.get, reverse=True)[:3]
        mlp_reasons = [names[j] for j in np.argsort(-gxi[r_])[:3]]
        rows.append((int(te.index[i]), round(p_mlp[i], 4), round(pd_card_te[i], 4), round(sc_te[i], 1), int(yte[i]),
                     "; ".join(f"{c} = {tef[c].values[i]:.4g} (−{lost[c]:.1f} điểm)" for c in card_reasons),
                     "; ".join(f"{n} ({gxi[r_, names.index(n)]:+.2f})" for n in mlp_reasons)))
    r4a = pd.DataFrame(rows, columns=["ID", "PD (MLP)", "PD (thẻ điểm)", "Điểm", "Thực tế",
                                      "3 lý do từ thẻ điểm (điểm bị mất so với nhóm tốt nhất)",
                                      "3 lý do từ MLP (gradient × đầu vào, đóng góp vào logit)"])
    savetab(r4a, "Bang_6_8_giai_thich_top5")
    out["r4a"] = r4a

    # ================================================= R4b: công bằng - bỏ SEX, MARRIAGE, AGE
    sens = ["SEX", "MARRIAGE", "AGE"]
    Xs_tr, Xs_va, Xs_te, names_s = make_sets(tr, va, te, "full", exclude=sens)
    w_ns, _ = train_logreg(Xs_tr, ytr.astype(float), "gd", eta=0.4, epochs=1500, lam=lam, momentum=True,
                           log_every=1500)
    m_ns = MLP([Xs_tr.shape[1]] + mlp.sizes[1:], "relu", "he", lam=mlp.lam, seed=SEED)
    train_mlp(m_ns, Xs_tr, ytr.astype(float), Xs_va, yva.astype(float), opt="momentum", eta=0.01, epochs=100,
              batch=128, patience=10, seed=SEED)
    variants = {
        ("Logistic", "có"): (predict_proba(w_full, Xva), predict_proba(w_full, Xte)),
        ("Logistic", "không"): (predict_proba(w_ns, Xs_va), predict_proba(w_ns, Xs_te)),
        ("MLP", "có"): (models["MLP tự cài đặt"][0], p_mlp),
        ("MLP", "không"): (m_ns.predict_proba(Xs_va), m_ns.predict_proba(Xs_te)),
    }
    sex = te["SEX"].values
    rows = []
    for (mname, use), (pv, pt) in variants.items():
        tau = best_threshold(yva, pv)[0]
        rec = [mname, use, roc_auc_score(yte, pt), tau]
        for g, gname in [(1, "nam"), (2, "nữ")]:
            s = sex == g
            flag = pt[s] >= tau
            rec += [np.mean(flag), np.sum(~flag & (yte[s] == 1)) / np.sum(yte[s] == 1), np.mean(pt[s])]
        rows.append(rec)
    r4b = pd.DataFrame(rows, columns=["Mô hình", "Dùng SEX/MARRIAGE/AGE", "AUC kiểm tra", "τ",
                                      "Gắn cờ - nam", "Bỏ sót - nam", "PD TB - nam",
                                      "Gắn cờ - nữ", "Bỏ sót - nữ", "PD TB - nữ"])
    grp = te.groupby("SEX")[TARGET].agg(["mean", "size"])
    out["sex_rate"] = grp
    savetab(r4b, "Bang_6_11_cong_bang", floatfmt=4)
    out["r4b"] = r4b

    # ================================================= B9.2: phân tích lỗi (MLP, ngưỡng chọn trên kiểm định)
    tau = thr["MLP tự cài đặt"]
    fn_idx = np.flatnonzero((yte == 1) & (p_mlp < tau))
    fp_idx = np.flatnonzero((yte == 0) & (p_mlp >= tau))
    pick = list(fn_idx[np.argsort(p_mlp[fn_idx])[:6]]) + list(fp_idx[np.argsort(-p_mlp[fp_idx])[:6]])
    cols = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "N_LATE", "MAX_LATE", "UTIL_MEAN", "PAY_RATIO1",
            "BILL_AMT1", "PAY_AMT1"]
    err = tef.iloc[pick][cols].copy()
    err.insert(0, "Loại lỗi", ["FN (bỏ sót)"] * 6 + ["FP (can thiệp nhầm)"] * 6)
    err.insert(1, "PD (MLP)", p_mlp[pick])
    err.insert(2, "Thực tế", yte[pick])
    savetab(err.reset_index(), "Bang_6_12_phan_tich_loi", floatfmt=4)
    out["err"] = err
    # thống kê nhóm nguyên nhân trên toàn bộ FN
    fn_df = tef.iloc[fn_idx]
    out["fn_groups"] = {
        "số FN": len(fn_idx), "số FP": len(fp_idx),
        "FN có PAY_0 <= 0 và N_LATE = 0": float(np.mean((fn_df["PAY_0"] <= 0) & (fn_df["N_LATE"] == 0))),
        "FN có PAY_0 = -2 (không chi tiêu)": float(np.mean(fn_df["PAY_0"] == -2)),
        "FN có UTIL_MEAN < 0,1": float(np.mean(fn_df["UTIL_MEAN"] < 0.1)),
        "FP có PAY_0 >= 2": float(np.mean(tef.iloc[fp_idx]["PAY_0"] >= 2)),
    }

    # ================================================= B9.2: giám sát trôi dữ liệu (PSI)
    def psi(expected, actual, bins=10):
        """Population Stability Index theo 10 nhóm thập phân vị của phân phối tham chiếu."""
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected, edges)[0] / len(expected)
        a = np.histogram(actual, edges)[0] / len(actual)
        e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
        return float(np.sum((a - e) * np.log(a / e)))
    p_mlp_tr = mlp.predict_proba(Xtr)
    psi_rows = [("PD của MLP", "huấn luyện → kiểm tra", psi(p_mlp_tr, p_mlp)),
                ("PD của MLP", "huấn luyện → kiểm định", psi(p_mlp_tr, models["MLP tự cài đặt"][0])),
                ("Điểm thẻ điểm", "huấn luyện → kiểm tra", psi(card_score(trf)[1], sc_te))]
    for c in ["LIMIT_BAL", "PAY_0", "UTIL_MEAN", "AGE"]:
        psi_rows.append((c, "huấn luyện → kiểm tra", psi(trf[c].values, tef[c].values)))
    psi_tab = pd.DataFrame(psi_rows, columns=["Đại lượng", "So sánh", "PSI"])
    savetab(psi_tab, "Bang_6_13_PSI", floatfmt=4)
    out["psi"] = psi_tab

    if verbose:
        print(psi_tab.to_string(index=False))
        for k in ["ivs", "pts_tab", "demo", "r2", "r3", "final", "test_tab", "r4a", "r4b"]:
            print(out[k].to_string(index=False) if k != "demo" else out[k].to_string())
        print("score vars", SCORE_VARS, "dropped", dropped)
        print("card max diff", out["card_max_diff"], "beta", beta.round(3), "b0", b0, "card auc va", out["card_auc_va"])
        print(err.round(3).to_string())
        print(out["fn_groups"])
        print(out["sex_rate"])
    return out


if __name__ == "__main__":
    t = time.time()
    run()
    print("time", time.time() - t)
