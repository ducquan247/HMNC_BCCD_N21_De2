"""Thí nghiệm khối B3 - tối ưu Gradient Descent cho hồi quy logistic (Chương 4 của báo cáo)."""
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from config import TARGET, SEED
from data_prep import get_data
from features import make_sets, Preprocessor, add_features, BASE_NUM, NEW_NUM, BASE_CAT
from optim_linear import (train_logreg, bce_loss, add_bias, predict_proba,
                          grad_check_logreg, hessian_condition)
from plotstyle import plt, C, GRAY, savefig, savetab


def sk_reference(X, y, lam):
    """Nghiệm tham chiếu scikit-learn cùng hệ số chính quy hóa: C = 1 / (n * lambda)."""
    sk = LogisticRegression(C=1.0 / (len(y) * lam), max_iter=10000, tol=1e-12).fit(X, y)
    return np.r_[sk.coef_.ravel(), sk.intercept_], sk


def updates_to(hist, f_star, tol):
    for t, J in hist:
        if J - f_star <= tol:
            return t
    return np.nan


def run(verbose=True):
    tr, va, te = get_data()
    ytr, yva = tr[TARGET].values.astype(float), va[TARGET].values
    Xtr, Xva, _, names = make_sets(tr, va, te, "full")
    n = len(ytr)
    out = {"names": names}

    # ------------------------------------------------ chọn lambda trên tập kiểm định
    rows = []
    for lam in [0.0, 1e-4, 1e-3, 1e-2, 1e-1]:
        w, h = train_logreg(Xtr, ytr, "gd", eta=0.4, epochs=1500, lam=lam,
                            momentum=True, beta=0.9, seed=SEED, log_every=1500)
        rows.append((lam, h[-1][1], roc_auc_score(yva, predict_proba(w, Xva)), np.linalg.norm(w[:-1])))
    lam_tab = pd.DataFrame(rows, columns=["lambda", "J huấn luyện", "AUC kiểm định", "||w||"])
    savetab(lam_tab, "Bang_4_1_chon_lambda", floatfmt=4)
    best = lam_tab.loc[lam_tab["AUC kiểm định"] >= lam_tab["AUC kiểm định"].max() - 5e-4]
    lam = float(best["lambda"].max())                  # chọn lambda lớn nhất trong vùng tốt nhất
    out["lam"], out["lam_tab"] = lam, lam_tab

    w_star, sk = sk_reference(Xtr, ytr, lam)
    f_star = bce_loss(w_star, add_bias(Xtr), ytr, lam)
    out["f_star"] = f_star

    # ------------------------------------------------ B3.1: GD theo lô, SGD, mini-batch
    cfg = [("GD theo lô", "gd", 1.0, None), ("SGD (B = 1)", "sgd", 0.01, None),
           ("Mini-batch (B = 64)", "minibatch", 0.1, 64)]
    rows, curves = [], {}
    for name, meth, eta, bs in cfg:
        t0 = time.time()
        log_every = 1 if meth == "gd" else (int(np.ceil(n / bs)) // 10 if bs else n // 10)
        w, h = train_logreg(Xtr, ytr, meth, eta=eta, epochs=30, batch=bs or 64, lam=lam, seed=SEED,
                            log_every=log_every)
        dt = time.time() - t0
        curves[name] = (np.array(h), eta, meth, bs)
        upd_per_ep = 1 if meth == "gd" else int(np.ceil(n / (bs or 1)))
        rows.append((name, eta, upd_per_ep, h[-1][0], h[-1][1], h[-1][1] - f_star,
                     roc_auc_score(yva, predict_proba(w, Xva)), dt))
    b31 = pd.DataFrame(rows, columns=["Phương pháp", "eta", "Cập nhật/epoch", "Tổng cập nhật (30 epoch)",
                                      "J cuối", "J - J*", "AUC kiểm định", "Thời gian (s)"])
    savetab(b31, "Bang_4_2_GD_SGD_minibatch", floatfmt=5)
    out["b31"] = b31

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, (name, (h, eta, meth, bs)) in enumerate(curves.items()):
        upd_per_ep = 1 if meth == "gd" else n / (bs or 1)
        ep = h[:, 0] / upd_per_ep
        axes[0].plot(ep, h[:, 1] - f_star, color=C[k], label=f"{name}, η = {eta:g}".replace(".", ","))
        axes[1].plot(np.maximum(h[:, 0], 1), h[:, 1] - f_star, color=C[k], label=name)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylabel("J(w) − J* (thang log)")
    axes[0].set_xlabel("Epoch (số lần duyệt hết tập huấn luyện)")
    axes[1].set_xlabel("Số lần cập nhật (thang log)")
    axes[1].set_xscale("log")
    axes[0].legend(fontsize=8)
    savefig(fig, "Hinh_4_1_GD_SGD_minibatch")

    # ------------------------------------------------ B3.2: momentum, Nesterov, Adam (theo lô)
    kappa, Lmax, Lmin = hessian_condition(Xtr, lam)
    out["kappa_std"], out["L_std"] = kappa, Lmax
    eta = round(1.0 / Lmax, 2)                          # cùng eta = 1/L cho GD, momentum, Nesterov
    out["eta_b32"] = eta
    cfg = [("GD thường", {}), ("Momentum β = 0,9", {"momentum": True}),
           ("Nesterov β = 0,9", {"nesterov": True}), ("Adam (η = 0,05)", {"adam": True})]
    rows, curves = [], {}
    for name, kw in cfg:
        e = 0.05 if kw.get("adam") else eta
        w, h = train_logreg(Xtr, ytr, "gd", eta=e, epochs=3000, lam=lam, seed=SEED, log_every=1, **kw)
        h = np.array(h)
        curves[name] = h
        rows.append((name, e, updates_to(h, f_star, 1e-2), updates_to(h, f_star, 1e-3),
                     updates_to(h, f_star, 1e-4), h[-1, 1] - f_star, roc_auc_score(yva, predict_proba(w, Xva))))
    b32 = pd.DataFrame(rows, columns=["Bộ tối ưu", "eta", "Cập nhật tới J−J*≤1e-2", "Cập nhật tới J−J*≤1e-3",
                                      "Cập nhật tới J−J*≤1e-4", "J−J* sau 3000", "AUC kiểm định"])
    savetab(b32, "Bang_4_3_momentum", floatfmt=6)
    out["b32"] = b32
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, (name, h) in enumerate(curves.items()):
        ax.plot(h[:, 0], np.maximum(h[:, 1] - f_star, 1e-12), color=C[k], label=name)
    ax.axhline(1e-3, color=GRAY, lw=1, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("Số lần cập nhật (GD theo lô, w̃(0) = 0)")
    ax.set_ylabel("J(w) − J* (thang log)")
    ax.legend(fontsize=8)
    savefig(fig, "Hinh_4_2_momentum_nesterov_adam")

    # ------------------------------------------------ B3.3: tốc độ học và chuẩn hóa
    etas = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 30.0]
    rows, curves = [], {}
    for e in etas:
        w, h = train_logreg(Xtr, ytr, "gd", eta=e, epochs=500, lam=lam, log_every=1)
        h = np.array(h)
        curves[e] = h
        J = h[:, 1]
        osc = int(np.sum(np.diff(J) > 0))
        state = ("phân kỳ" if (not np.isfinite(J[-1]) or J[-1] > J[0])
                 else "dao động" if osc > 5 else "hội tụ chậm" if J[-1] - f_star > 1e-2 else "hội tụ")
        rows.append((e, J[-1], J[-1] - f_star, osc, state))
    b33 = pd.DataFrame(rows, columns=["eta", "J sau 500 bước", "J − J*", "Số bước J tăng", "Nhận xét"])
    b33["2/L"] = 2.0 / Lmax
    savetab(b33, "Bang_4_4_toc_do_hoc", floatfmt=5)
    out["b33"] = b33
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, e in enumerate(etas):
        h = curves[e]
        ax.plot(h[:, 0], h[:, 1], color=C[k], label=f"η = {e:g}".replace(".", ","))
    ax.axhline(f_star, color=GRAY, lw=1, ls="--")
    ax.text(500, f_star, " J*", color=GRAY, va="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("Số lần cập nhật (GD theo lô)")
    ax.set_ylabel("J(w) (thang log)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    savefig(fig, "Hinh_4_3_toc_do_hoc")

    # chuẩn hóa z-score so với không chuẩn hóa (vẫn cắt ngoại lai, one-hot giống nhau)
    trf, vaf = add_features(tr), add_features(va)
    pp_raw = Preprocessor(BASE_NUM + NEW_NUM, BASE_CAT, scale=False).fit(trf)
    Xr = pp_raw.transform(trf)
    kappa_raw, Lraw, _ = hessian_condition(Xr, lam)
    out["kappa_raw"], out["L_raw"] = kappa_raw, Lraw
    rows, curves = [], {}
    for name, X, L in [("z-score", Xtr, Lmax), ("không chuẩn hóa", Xr, Lraw)]:
        e = 1.0 / L                                     # bước an toàn 1/L cho từng trường hợp
        w, h = train_logreg(X, ytr, "gd", eta=e, epochs=2000, lam=lam, log_every=1)
        h = np.array(h)
        curves[name] = h
        rows.append((name, hessian_condition(X, lam)[0], L, e, updates_to(h, f_star, 1e-2), h[-1, 1],
                     roc_auc_score(yva, predict_proba(w, pp_raw.transform(vaf) if name != "z-score" else Xva))))
    with np.errstate(over="ignore", invalid="ignore"):
        w, h_bad = train_logreg(Xr, ytr, "gd", eta=1e-3, epochs=50, lam=lam, log_every=1)
    rows.append(("không chuẩn hóa, η = 0,001", kappa_raw, Lraw, 1e-3, np.nan, h_bad[-1][1], np.nan))
    b33b = pd.DataFrame(rows, columns=["Dữ liệu", "Số điều kiện κ(H)", "L = λmax(H)", "eta", "Bước tới J−J*≤1e-2",
                                       "J sau 2000 bước", "AUC kiểm định"])
    savetab(b33b, "Bang_4_5_chuan_hoa", floatfmt=6)
    out["b33b"] = b33b
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for k, (name, h) in enumerate(curves.items()):
        ax.plot(h[:, 0], h[:, 1] - f_star, color=C[k], label=f"{name} (η = 1/L)")
    ax.set_yscale("log")
    ax.set_xlabel("Số lần cập nhật (GD theo lô)")
    ax.set_ylabel("J(w) − J* (thang log)")
    ax.legend(fontsize=8)
    savefig(fig, "Hinh_4_4_chuan_hoa")

    # ------------------------------------------------ B3.4: kiểm tra gradient và đối chiếu sklearn
    rng = np.random.default_rng(SEED)
    sub = rng.choice(n, 50, replace=False)
    wr = rng.normal(0, 0.5, Xtr.shape[1] + 1)
    err, _, _ = grad_check_logreg(wr, add_bias(Xtr[sub]), ytr[sub], lam)
    w_gd, _ = train_logreg(Xtr, ytr, "gd", eta=eta, epochs=3000, lam=lam, momentum=True, log_every=500)
    auc_gd = roc_auc_score(yva, predict_proba(w_gd, Xva))
    auc_sk = roc_auc_score(yva, sk.predict_proba(Xva)[:, 1])
    b34 = pd.DataFrame([
        ("Sai số tương đối gradient (50 mẫu, float64)", err),
        ("J của nghiệm tự cài đặt", bce_loss(w_gd, add_bias(Xtr), ytr, lam)),
        ("J của scikit-learn (C = 1/(nλ))", f_star),
        ("max |w_tự_cài − w_sklearn|", np.abs(w_gd - w_star).max()),
        ("AUC kiểm định - tự cài đặt", auc_gd),
        ("AUC kiểm định - scikit-learn", auc_sk),
        ("|Chênh lệch AUC|", abs(auc_gd - auc_sk)),
    ], columns=["Đại lượng", "Giá trị"])
    savetab(b34, "Bang_4_6_kiem_tra_gradient_sklearn")
    out["b34"] = b34
    out["w_logreg"] = w_gd
    np.save(__import__("config").CACHE_DIR / "w_logreg_full.npy", w_gd)
    if verbose:
        for k in ["lam_tab", "b31", "b32", "b33", "b33b", "b34"]:
            print(out[k].to_string(index=False))
        print("lambda =", lam, "kappa std", kappa, "L", Lmax, "kappa raw", kappa_raw)
    return out


if __name__ == "__main__":
    t = time.time()
    run()
    print("time", time.time() - t)
