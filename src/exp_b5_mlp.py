"""Thí nghiệm khối B5 - MLP tự cài đặt, lan truyền ngược (Chương 5 của báo cáo) và B4.4."""
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
from sklearn.neural_network import MLPClassifier

from config import TARGET, SEED, CACHE_DIR
from data_prep import get_data
from features import make_sets
from mlp import MLP, train_mlp
from optim_linear import predict_proba
from perceptron import score
from plotstyle import plt, C, GRAY, savefig, savetab

ETA = {"sgd": 0.05, "momentum": 0.01, "nesterov": 0.01, "adam": 0.001}


def fit_eval(sizes, act, init, Xtr, ytr, Xva, yva, lam=1e-4, opt="momentum", epochs=100,
             patience=10, seed=SEED, eta=None):
    m = MLP(sizes, act, init, lam=lam, seed=seed)
    h = train_mlp(m, Xtr, ytr, Xva, yva, opt=opt, eta=eta or ETA[opt], epochs=epochs, batch=128,
                  patience=patience, seed=seed, auc_fn=roc_auc_score)
    return m, h, roc_auc_score(yva, m.predict_proba(Xva))


def run(verbose=True):
    tr, va, te = get_data()
    ytr, yva = tr[TARGET].values.astype(float), va[TARGET].values.astype(float)
    Xtr, Xva, _, names = make_sets(tr, va, te, "full")
    d = Xtr.shape[1]
    out = {}
    seeds = [SEED, SEED + 1, SEED + 2]

    # ------------------------------------------------ B5.2: kiểm tra gradient toàn bộ tham số
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(ytr), 40, replace=False)
    rows = []
    for sizes, act in [([d, 8, 1], "tanh"), ([d, 8, 6, 1], "sigmoid"), ([d, 6, 5, 4, 1], "tanh")]:
        m = MLP(sizes, act, "xavier", lam=1e-3, seed=SEED)
        per, total = m.grad_check(Xtr[sub], ytr[sub])
        arch = "-".join(map(str, sizes)) + f" ({act})"
        for name, shape, err in per:
            rows.append((arch, name, f"{shape}", err))
        rows.append((arch, "TOÀN BỘ", f"{m.n_params} tham số", total))
    gc = pd.DataFrame(rows, columns=["Kiến trúc", "Tham số", "Kích thước", "Sai số tương đối"])
    savetab(gc, "Bang_5_1_kiem_tra_gradient_MLP")
    out["gc"] = gc

    # ------------------------------------------------ B5.3a: kiến trúc (ReLU, He)
    rows = []
    for hidden in [[16], [32, 16], [64, 32, 16]]:
        aucs, eps, nps = [], [], None
        for s in seeds:
            m, h, auc = fit_eval([d] + hidden + [1], "relu", "he", Xtr, ytr, Xva, yva, seed=s)
            aucs.append(auc)
            eps.append(h.get("best_epoch", np.nan))
            nps = m.n_params
        rows.append(("-".join(map(str, [d] + hidden + [1])), nps, np.mean(aucs), np.std(aucs), np.mean(eps)))
    arch = pd.DataFrame(rows, columns=["Kiến trúc", "Số tham số", "AUC kiểm định (TB)", "AUC (ĐLC)",
                                       "Epoch tốt nhất (TB)"])
    savetab(arch, "Bang_5_2_kien_truc", floatfmt=4)
    out["arch"] = arch

    # ------------------------------------------------ B5.3b: hàm kích hoạt (kiến trúc 32-16)
    rows = []
    for act, init in [("sigmoid", "xavier"), ("tanh", "xavier"), ("relu", "he")]:
        aucs, eps = [], []
        for s in seeds:
            m, h, auc = fit_eval([d, 32, 16, 1], act, init, Xtr, ytr, Xva, yva, seed=s)
            aucs.append(auc)
            eps.append(h.get("best_epoch", np.nan))
        rows.append((act, init, np.mean(aucs), np.std(aucs), np.mean(eps)))
    acts = pd.DataFrame(rows, columns=["Kích hoạt ẩn", "Khởi tạo", "AUC kiểm định (TB)", "AUC (ĐLC)",
                                       "Epoch tốt nhất (TB)"])
    savetab(acts, "Bang_5_3_ham_kich_hoat", floatfmt=4)
    out["acts"] = acts

    # ------------------------------------------------ B5.3c: khởi tạo (tanh 32-16)
    rows = []
    for init in ["zero", "const", "small", "xavier", "he"]:
        m, h, auc = fit_eval([d, 32, 16, 1], "tanh", init, Xtr, ytr, Xva, yva, seed=SEED)
        W1 = m.W[0]
        distinct = len(np.unique(np.round(W1, 8), axis=0))
        rows.append((init, auc, distinct, float(np.std(W1, axis=0).mean()), h.get("best_epoch", np.nan)))
    inits = pd.DataFrame(rows, columns=["Khởi tạo", "AUC kiểm định", "Số hàng khác nhau của W(1) (/32)",
                                        "ĐLC giữa các nút ẩn", "Epoch tốt nhất"])
    savetab(inits, "Bang_5_4_khoi_tao", floatfmt=4)
    out["inits"] = inits

    # ------------------------------------------------ B5.3d: gradient biến mất (mạng sâu 6 tầng ẩn)
    deep = [d] + [32] * 6 + [1]
    rows = []
    sub2 = rng.choice(len(ytr), 2000, replace=False)
    for act, init in [("sigmoid", "xavier"), ("tanh", "xavier"), ("relu", "he")]:
        m = MLP(deep, act, init, seed=SEED)
        gn = m.layer_grad_norms(Xtr[sub2], ytr[sub2])
        rows.append([act + " + " + init] + gn)
    vg = pd.DataFrame(rows, columns=["Cấu hình"] + [f"||dJ/dW({l})||" for l in range(1, len(deep))])
    savetab(vg, "Bang_5_5_gradient_bien_mat", floatfmt=8)
    out["vg"] = vg
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for k, r in enumerate(rows):
        ax.plot(range(1, len(deep)), r[1:], marker="o", ms=5, color=C[k], label=r[0])
    ax.set_yscale("log")
    ax.set_xlabel("Tầng l (1 = gần đầu vào, 7 = tầng ra)")
    ax.set_ylabel("Chuẩn gradient ||∂J/∂W(l)|| (thang log)")
    ax.legend(fontsize=8)
    savefig(fig, "Hinh_5_1_gradient_bien_mat")

    # ------------------------------------------------ B5.4a: bộ tối ưu (không dừng sớm, 60 epoch)
    curves, rows = {}, []
    for opt in ["sgd", "momentum", "nesterov", "adam"]:
        m, h, auc = fit_eval([d, 32, 16, 1], "relu", "he", Xtr, ytr, Xva, yva, opt=opt, patience=None,
                             epochs=60)  # 60 epoch, không dừng sớm, để so sánh đường cong
        curves[opt] = h
        rows.append((opt, ETA[opt], h["train_loss"][10], h["train_loss"][-1], min(h["val_loss"]),
                     int(np.argmin(h["val_loss"])), max(h["val_auc"])))
    opts = pd.DataFrame(rows, columns=["Bộ tối ưu", "eta", "J huấn luyện epoch 10", "J huấn luyện epoch 60",
                                       "J kiểm định nhỏ nhất", "tại epoch", "AUC kiểm định lớn nhất"])
    savetab(opts, "Bang_5_6_bo_toi_uu", floatfmt=4)
    out["opts"] = opts
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    names_opt = {"sgd": "SGD mini-batch", "momentum": "Momentum", "nesterov": "Nesterov", "adam": "Adam"}
    for k, (opt, h) in enumerate(curves.items()):
        axes[0].plot(h["epoch"], h["train_loss"], color=C[k], label=f"{names_opt[opt]} (η = {ETA[opt]:g})".replace(".", ","))
        axes[1].plot(h["epoch"], h["val_loss"], color=C[k], label=names_opt[opt])
    axes[0].set_title("Tập huấn luyện", fontsize=9)
    axes[1].set_title("Tập kiểm định", fontsize=9)
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("J = BCE trung bình")
    axes[0].set_ylim(0.38, 0.5)
    axes[0].legend(fontsize=8)
    savefig(fig, "Hinh_5_2_bo_toi_uu")

    # ------------------------------------------------ B5.4b: chính quy hóa L2 + dừng sớm, quá khớp
    big = [d, 128, 64, 1]
    rows, lc = [], {}
    for lam in [0.0, 1e-4, 1e-3, 1e-2]:
        m, h, _ = fit_eval(big, "relu", "he", Xtr, ytr, Xva, yva, lam=lam, patience=None, epochs=120)
        lc[lam] = h
        j = int(np.argmin(h["val_loss"]))
        rows.append((lam, h["train_loss"][-1], h["val_loss"][-1], h["val_loss"][j], j,
                     h["val_auc"][-1], h["val_auc"][j]))
    reg = pd.DataFrame(rows, columns=["lambda", "J huấn luyện (epoch 120)", "J kiểm định (epoch 120)",
                                      "J kiểm định nhỏ nhất", "Epoch dừng sớm", "AUC kiểm định (epoch 120)",
                                      "AUC kiểm định (dừng sớm)"])
    savetab(reg, "Bang_5_7_L2_dung_som", floatfmt=4)
    out["reg"] = reg
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for k, (lam, h) in enumerate(lc.items()):
        lab = f"λ = {lam:g}".replace(".", ",")
        axes[0].plot(h["epoch"], h["train_loss"], color=C[k], ls="--", lw=1.5)
        axes[0].plot(h["epoch"], h["val_loss"], color=C[k], label=lab)
        axes[1].plot(h["epoch"], h["val_auc"], color=C[k], label=lab)
    axes[0].set_ylabel("J (nét liền: kiểm định, nét đứt: huấn luyện)")
    axes[1].set_ylabel("AUC kiểm định")
    axes[1].set_ylim(0.70, 0.79)
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[0].set_ylim(0.3, 0.6)
    axes[0].legend(fontsize=8)
    savefig(fig, "Hinh_5_3_duong_cong_hoc_L2")

    # ------------------------------------------------ chọn cấu hình cuối trên tập kiểm định
    rows, best = [], (-1, None)
    for hidden in [[32, 16], [64, 32]]:
        for lam in [1e-4, 1e-3, 1e-2]:
            aucs, ms = [], []
            for s in seeds:
                m, h, auc = fit_eval([d] + hidden + [1], "relu", "he", Xtr, ytr, Xva, yva, lam=lam, seed=s)
                aucs.append(auc)
                ms.append((auc, m, h))
            rows.append(("-".join(map(str, [d] + hidden + [1])), lam, np.mean(aucs), np.std(aucs)))
            if np.mean(aucs) > best[0]:
                top = max(ms, key=lambda t: t[0])
                best = (np.mean(aucs), (hidden, lam, top[1], top[2]))
    grid = pd.DataFrame(rows, columns=["Kiến trúc", "lambda", "AUC kiểm định (TB 3 hạt giống)", "ĐLC"])
    savetab(grid, "Bang_5_8_chon_cau_hinh", floatfmt=4)
    hidden, lam, m_best, h_best = best[1]
    out["grid"], out["final_cfg"] = grid, {"hidden": hidden, "lam": lam, "best_epoch": h_best.get("best_epoch")}
    with open(CACHE_DIR / "mlp_final.pkl", "wb") as f:
        pickle.dump({"params": m_best.get_params(), "sizes": m_best.sizes, "lam": lam}, f)
    p_mlp = m_best.predict_proba(Xva)

    # ------------------------------------------------ B5.5: đối chứng scikit-learn
    rows = []
    for solver, kw in [("sgd + momentum", dict(solver="sgd", momentum=0.9, nesterovs_momentum=False,
                                                learning_rate_init=ETA["momentum"])),
                       ("adam", dict(solver="adam", learning_rate_init=ETA["adam"]))]:
        aucs = []
        for s in seeds:
            # sklearn cộng (alpha/2)*||W||^2 / cỡ lô vào mất mát -> alpha = lambda * cỡ lô
            sk = MLPClassifier(hidden_layer_sizes=tuple(hidden), activation="relu", alpha=lam * 128,
                               batch_size=128, max_iter=200, early_stopping=True, validation_fraction=0.1,
                               n_iter_no_change=10, random_state=s, **kw)
            sk.fit(Xtr, ytr)
            aucs.append(roc_auc_score(yva, sk.predict_proba(Xva)[:, 1]))
        rows.append((f"scikit-learn MLPClassifier ({solver})", np.mean(aucs), np.std(aucs), sk.n_iter_))
    own = grid.loc[(grid["Kiến trúc"] == "-".join(map(str, [d] + hidden + [1]))) & (grid["lambda"] == lam)]
    rows.insert(0, ("MLP tự cài đặt (momentum)", float(own.iloc[0, 2]), float(own.iloc[0, 3]),
                    h_best.get("best_epoch")))
    skt = pd.DataFrame(rows, columns=["Mô hình", "AUC kiểm định (TB 3 hạt giống)", "ĐLC", "Số epoch"])
    savetab(skt, "Bang_5_9_doi_chung_sklearn", floatfmt=4)
    out["sk"] = skt

    # ------------------------------------------------ B4.4: so sánh perceptron, logistic, MLP (kiểm định)
    w_log = np.load(CACHE_DIR / "w_logreg_full.npy")
    w_poc = np.load(CACHE_DIR / "w_pocket_full.npy")
    yv = yva.astype(int)
    cand = {"Perceptron (Pocket)": (score(w_poc, Xva), 0.0),
            "Hồi quy logistic (GD)": (predict_proba(w_log, Xva), 0.5),
            "MLP tự cài đặt": (p_mlp, 0.5)}
    rows = []
    for name, (s, thr) in cand.items():
        pred = (s > thr).astype(int) if name.startswith("Perceptron") else (s >= thr).astype(int)
        rows.append((name, roc_auc_score(yv, s), accuracy_score(yv, pred), precision_score(yv, pred),
                     recall_score(yv, pred), f1_score(yv, pred), pred.mean()))
    cmp_ = pd.DataFrame(rows, columns=["Mô hình", "AUC", "Accuracy", "Precision", "Recall", "F1",
                                       "Tỉ lệ dự đoán vỡ nợ"])
    savetab(cmp_, "Bang_4_10_so_sanh_perceptron_logistic_MLP", floatfmt=4)
    out["cmp"] = cmp_

    if verbose:
        for k in ["gc", "arch", "acts", "inits", "vg", "opts", "reg", "grid", "sk", "cmp"]:
            print(out[k].to_string(index=False))
        print("final", out["final_cfg"])
    return out


if __name__ == "__main__":
    t = time.time()
    run()
    print("time", time.time() - t)
