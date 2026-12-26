"""Thí nghiệm khối B4 - perceptron, Pocket, kiểm tra khả tách (Chương 4 của báo cáo)."""
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import TARGET, SEED, CACHE_DIR
from data_prep import get_data
from features import make_sets, Preprocessor, add_features, BASE_NUM, NEW_NUM, BASE_CAT, PCA_np
from perceptron import pla, score, check_separable_lp, max_separable_violation_lp, n_errors
from optim_linear import add_bias, train_logreg, predict_proba
from mlp import MLP, train_mlp
from plotstyle import plt, C, GRAY, savefig, savetab


def pm1(y01):
    return np.where(y01 == 1, 1.0, -1.0)


def run(verbose=True, lam=1e-3):
    tr, va, te = get_data()
    ytr01, yva01 = tr[TARGET].values, va[TARGET].values
    ytr, yva = pm1(ytr01), pm1(yva01)
    Xtr, Xva, _, names = make_sets(tr, va, te, "full")
    n = len(ytr)
    out = {}

    # ------------------------------------------------ B4.2: kiểm tra khả tách tuyến tính
    status, msg = check_separable_lp(Xtr, ytr)
    slack, n_mis_lp, w_lp = max_separable_violation_lp(Xtr, ytr)
    out["lp"] = {"status": status, "msg": msg, "slack": slack, "n_mis_lp": n_mis_lp}

    # ------------------------------------------------ B4.1/B4.3: PLA và Pocket, lần chạy chính
    t0 = time.time()
    main = pla(Xtr, ytr, max_epochs=30, eta=1.0, order="shuffle", seed=SEED)
    out["time_main"] = time.time() - t0
    h = main["hist"]
    out["main"] = main
    np.save(CACHE_DIR / "w_pocket_full.npy", main["w_pocket"])
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(h["epoch"][1:], h["err_pla"][1:], color=C[0], marker="o", ms=4, label="PLA (w̃ cuối mỗi epoch)")
    ax.plot(h["epoch"][1:], h["err_pocket"][1:], color=C[1], marker="s", ms=4, label="Pocket (w̃ trong túi)")
    ax.axhline(int((ytr == 1).sum()), color=GRAY, lw=1, ls="--")
    ax.text(1, (ytr == 1).sum() + 40, "đoán toàn bộ −1 (không vỡ nợ)", color=GRAY, fontsize=8, va="bottom", ha="left")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Số mẫu huấn luyện bị phân loại sai")
    ax.legend(fontsize=8)
    savefig(fig, "Hinh_4_5_PLA_Pocket_loi_theo_epoch")

    # thành phần lỗi của Pocket: lớp nào bị sai nhiều?
    g = add_bias(Xtr) @ main["w_pocket"]
    pred = np.where(g > 0, 1, -1)
    out["pocket_confusion"] = {
        "FN (vỡ nợ bị đoán -1)": int(np.sum((ytr == 1) & (pred == -1))),
        "FP (không vỡ nợ bị đoán +1)": int(np.sum((ytr == -1) & (pred == 1))),
        "Tỉ lệ dự đoán +1": float(np.mean(pred == 1)),
    }
    gp = add_bias(Xtr) @ main["w"]
    out["pla_confusion"] = {
        "FN": int(np.sum((ytr == 1) & (gp <= 0))), "FP": int(np.sum((ytr == -1) & (gp > 0)))}

    # ------------------------------------------------ B4.3: chuẩn hóa và thứ tự duyệt (5 hạt giống)
    trf = add_features(tr)
    Xraw = Preprocessor(BASE_NUM + NEW_NUM, BASE_CAT, scale=False).fit(trf).transform(trf)
    vaf = add_features(va)
    Xraw_va = Preprocessor(BASE_NUM + NEW_NUM, BASE_CAT, scale=False).fit(trf).transform(vaf)
    rows, curves = [], {"z-score": [], "không chuẩn hóa": []}
    for data_name, X, Xv in [("z-score", Xtr, Xva), ("không chuẩn hóa", Xraw, Xraw_va)]:
        for s in range(5):
            r = pla(X, ytr, max_epochs=10, eta=1.0, order="shuffle", seed=SEED + s)
            hh = r["hist"]
            curves[data_name].append(hh["err_pocket"])
            rows.append((data_name, SEED + s, hh["err_pla"][-1], hh["err_pocket"][-1],
                         np.mean(hh["err_pla"][1:]), hh["updates"][-1],
                         roc_auc_score(yva01, score(r["w_pocket"], Xv))))
    seeds = pd.DataFrame(rows, columns=["Dữ liệu", "Hạt giống", "Lỗi PLA epoch 10", "Lỗi Pocket epoch 10",
                                        "Lỗi PLA TB 10 epoch", "Số cập nhật", "AUC kiểm định (Pocket)"])
    agg = seeds.groupby("Dữ liệu", sort=False).agg(["mean", "std"]).drop(columns="Hạt giống")
    agg.columns = [f"{a} ({'TB' if b == 'mean' else 'ĐLC'})" for a, b in agg.columns]
    savetab(seeds, "Bang_4_7_PLA_hat_giong_chi_tiet", floatfmt=4)
    savetab(agg.reset_index(), "Bang_4_8_PLA_hat_giong_tong_hop", floatfmt=4)
    out["seeds"], out["seeds_agg"] = seeds, agg

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for k, (name, cs) in enumerate(curves.items()):
        cs = np.array(cs)[:, 1:]
        ep = np.arange(1, cs.shape[1] + 1)
        ax.plot(ep, cs.mean(axis=0), color=C[k], label=f"Pocket, {name} (TB 5 hạt giống)")
        ax.fill_between(ep, cs.min(axis=0), cs.max(axis=0), color=C[k], alpha=0.15, lw=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Số lỗi huấn luyện của Pocket")
    ax.legend(fontsize=8)
    savefig(fig, "Hinh_4_6_Pocket_chuan_hoa_thu_tu")

    # thứ tự cố định (theo chỉ số tập huấn luyện)
    rf = pla(Xtr, ytr, max_epochs=10, order="fixed")
    out["fixed_order"] = (rf["hist"]["err_pla"][-1], rf["hist"]["err_pocket"][-1])

    # ------------------------------------------------ B4.3: bất biến theo eta khi w̃(0) = 0
    r1 = pla(Xtr, ytr, max_epochs=3, eta=1.0, order="shuffle", seed=SEED)
    r2 = pla(Xtr, ytr, max_epochs=3, eta=0.01, order="shuffle", seed=SEED)
    nz = np.abs(r1["w"]) > 1e-12
    ratio = r2["w"][nz] / r1["w"][nz]
    same_pred = np.array_equal(np.sign(add_bias(Xtr) @ r1["w"]), np.sign(add_bias(Xtr) @ r2["w"]))
    eta_tab = pd.DataFrame([
        ("Số lần cập nhật (η = 1)", r1["hist"]["updates"][-1]),
        ("Số lần cập nhật (η = 0,01)", r2["hist"]["updates"][-1]),
        ("min / max của w̃(η=0,01) / w̃(η=1) (thành phần khác 0)", f"{ratio.min():.6f} / {ratio.max():.6f}"),
        ("max |w̃(η=0,01) − 0,01·w̃(η=1)|", f"{np.abs(r2['w'] - 0.01 * r1['w']).max():.2e}"),
        ("Dự đoán trên tập huấn luyện giống hệt nhau", same_pred),
        ("Lỗi Pocket (η = 1 / η = 0,01)", f"{r1['hist']['err_pocket'][-1]} / {r2['hist']['err_pocket'][-1]}"),
    ], columns=["Đại lượng", "Giá trị"])
    savetab(eta_tab, "Bang_4_9_bat_bien_eta")
    out["eta_tab"] = eta_tab

    # ------------------------------------------------ B4.4: vùng quyết định trên mặt phẳng PC1-PC2
    pca = PCA_np().fit(Xtr)
    Z, Zv = pca.transform(Xtr, 2), pca.transform(Xva, 2)
    mu, sd = Z.mean(0), Z.std(0)
    Z, Zv = (Z - mu) / sd, (Zv - mu) / sd
    rp = pla(Z, ytr, max_epochs=20, seed=SEED)
    wl, _ = train_logreg(Z, ytr01.astype(float), "gd", eta=0.5, epochs=1000, lam=lam, momentum=True)
    m2 = MLP([2, 16, 8, 1], "relu", "he", lam=1e-4, seed=SEED)
    train_mlp(m2, Z, ytr01.astype(float), Zv, yva01.astype(float), opt="momentum", eta=0.02,
              epochs=60, batch=128, patience=10, seed=SEED)
    aucs = {"Perceptron (Pocket)": roc_auc_score(yva01, score(rp["w_pocket"], Zv)),
            "Hồi quy logistic": roc_auc_score(yva01, predict_proba(wl, Zv)),
            "MLP 2-16-8-1": roc_auc_score(yva01, m2.predict_proba(Zv))}
    out["region_auc"] = aucs
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(Zv), 1500, replace=False)
    lo = Zv[sub].min(axis=0) - 0.3
    hi = Zv[sub].max(axis=0) + 0.3
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    G = np.c_[gx.ravel(), gy.ravel()]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    preds = {"Perceptron (Pocket)": (score(rp["w_pocket"], G) > 0),
             "Hồi quy logistic": predict_proba(wl, G) >= 0.5,
             "MLP 2-16-8-1": m2.predict_proba(G) >= 0.5}
    for ax, (name, P) in zip(axes, preds.items()):
        ax.contourf(gx, gy, P.reshape(gx.shape).astype(float), levels=[-0.5, 0.5, 1.5],
                    colors=["#eef4fc", "#fde3d6"])
        ax.contour(gx, gy, P.reshape(gx.shape).astype(float), levels=[0.5], colors=[GRAY], linewidths=1)
        for lab, col, nm in [(0, C[0], "không vỡ nợ"), (1, C[1], "vỡ nợ")]:
            s = sub[yva01[sub] == lab]
            ax.scatter(Zv[s, 0], Zv[s, 1], s=6, color=col, alpha=0.5, lw=0, label=nm)
        ax.set_title(f"{name}\nAUC kiểm định = {aucs[name]:.3f}".replace(".", ","), fontsize=9)
        ax.set_xlabel("PC1 (đã chuẩn hóa)")
        ax.grid(False)
    axes[0].set_ylabel("PC2 (đã chuẩn hóa)")
    axes[0].legend(fontsize=8, loc="upper right", markerscale=2)
    savefig(fig, "Hinh_4_7_vung_quyet_dinh_PC1_PC2")
    out["pca_load_2"] = pd.DataFrame(pca.components_[:2].T, index=names, columns=["PC1", "PC2"])

    if verbose:
        print("LP:", out["lp"])
        print("main hist", h)
        print("pocket conf", out["pocket_confusion"], "pla conf", out["pla_confusion"])
        print(agg.round(4).to_string())
        print("fixed order", out["fixed_order"])
        print(eta_tab.to_string(index=False))
        print("region auc", aucs)
        print(out["pca_load_2"].round(3).sort_values("PC1").to_string())
    return out


if __name__ == "__main__":
    t = time.time()
    run()
    print("time", time.time() - t)
