"""B7 - In kết quả để đối chiếu với phần tính tay ở Phụ lục A của báo cáo.

Bài toán hai lớp: vỡ nợ (+1) và không vỡ nợ (-1).
Chọn mẫu đúng theo đoạn mã quy định trong đề (mục B7), SEED = 2026 + G.
Hai đặc trưng: hai biến GỐC có tiêu chí Fisher lớn nhất trên tập huấn luyện,
chuẩn hóa z-score theo tập huấn luyện; mọi đầu vào làm tròn 4 chữ số thập phân.
"""
import numpy as np
import pandas as pd

from config import TARGET, SEED, NUM_COLS, TAB_DIR
from data_prep import get_data
from features import fisher_score
from optim_linear import sigmoid
from plotstyle import savetab

R = 4
lines = []


def P(*a):
    s = " ".join(str(x) for x in a)
    lines.append(s)
    print(s)


def f4(v):
    return np.array2string(np.round(np.asarray(v, dtype=float), R), separator="; ",
                           formatter={"float_kind": lambda x: f"{x:.4f}"})


def run():
    tr, _, _ = get_data()
    y_train = tr[TARGET].values                       # thứ tự của tập huấn luyện (sắp theo ID)

    # 1) hai đặc trưng gốc có Fisher lớn nhất (tính trên giá trị gốc của tập huấn luyện)
    fis = pd.Series({c: fisher_score(tr[c].values.astype(float), y_train) for c in NUM_COLS}).sort_values(ascending=False)
    f1, f2 = fis.index[:2]
    P(f"Hai đặc trưng có Fisher lớn nhất: {f1} (F = {fis[f1]:.4f}), {f2} (F = {fis[f2]:.4f})")
    mu = tr[[f1, f2]].mean().values
    sd = tr[[f1, f2]].std(ddof=0).values
    P(f"Trung bình huấn luyện: {f4(mu)}; độ lệch chuẩn (chia n): {f4(sd)}")

    # 2) chọn mẫu theo đúng đoạn mã của đề
    rng = np.random.default_rng(SEED)                 # SEED = 2026 + G
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    idx = [p[0], n[0], p[1], n[1], p[2], n[2]]
    raw = tr[[f1, f2]].values[idx].astype(float)
    X = np.round((raw - mu) / sd, R)                  # đầu vào đã làm tròn 4 chữ số
    y01 = y_train[idx].astype(float)
    ypm = np.where(y01 == 1, 1.0, -1.0)
    samp = pd.DataFrame({"Thứ tự": range(1, 7), "Vị trí trong tập huấn luyện": idx,
                         "ID": tr.index.values[idx], f1: raw[:, 0], f2: raw[:, 1],
                         f"x1 = z({f1})": X[:, 0], f"x2 = z({f2})": X[:, 1], "y (0/1)": y01, "y (±1)": ypm})
    savetab(samp, "Bang_A_1_sau_mau_tinh_tay")
    P(samp.to_string(index=False))
    Xt = np.hstack([X, np.ones((6, 1))])              # x̃ = (x1, x2, 1)

    # ================= B7.1 (a): một bước GD theo lô cho hồi quy logistic
    P("\n=== B7.1(a) Một bước GD theo lô, hồi quy logistic, w̃(0) = 0, η = 0,1 ===")
    w0 = np.zeros(3)
    z = Xt @ w0
    yh = sigmoid(z)
    J0 = -np.mean(y01 * np.log(yh) + (1 - y01) * np.log(1 - yh))
    g = Xt.T @ (yh - y01) / 6
    w1 = w0 - 0.1 * g
    yh1 = sigmoid(Xt @ w1)
    J1 = -np.mean(y01 * np.log(yh1) + (1 - y01) * np.log(1 - yh1))
    P("ŷ(0) =", f4(yh), " J(0) =", f"{J0:.4f}")
    P("ŷ − y =", f4(yh - y01))
    P("∇J = (1/6) X̃ᵀ(ŷ − y) =", f4(g), "(thứ tự: w1, w2, b)")
    P("w̃(1) = w̃(0) − 0,1·∇J =", f4(w1))
    P("z(1) =", f4(Xt @ w1), " ŷ(1) =", f4(yh1), " J(1) =", f"{J1:.4f}")
    savetab(pd.DataFrame({"Mẫu": range(1, 7), "y": y01, "ŷ(0)": yh, "ŷ−y": yh - y01, "z(1)": Xt @ w1,
                          "ŷ(1)": yh1}), "Bang_A_2_GD_logistic", floatfmt=4)

    # ================= B7.1 (b): một epoch PLA
    P("\n=== B7.1(b) Một epoch PLA, w̃(0) = 0, η = 1, thứ tự 1..6 ===")
    w = np.zeros(3)
    rows = []
    for i in range(6):
        gi = Xt[i] @ w
        upd = ypm[i] * gi <= 0
        if upd:
            w = w + ypm[i] * Xt[i]
        rows.append((i + 1, ypm[i], round(gi, R), round(ypm[i] * gi, R), "có" if upd else "không",
                     f4(w)))
        P(f"Bước {i + 1}: g = {gi:.4f}, y·g = {ypm[i] * gi:.4f}, cập nhật: {'có' if upd else 'không'}, w̃ = {f4(w)}")
    savetab(pd.DataFrame(rows, columns=["Bước", "y", "g = w̃·x̃", "y·g", "Cập nhật", "w̃ sau bước"]),
            "Bang_A_3_PLA_mot_epoch")

    # ================= B7.2: mạng 2-2-1 trên mẫu thứ nhất
    P("\n=== B7.2 Mạng 2-2-1 (sigmoid - sigmoid, BCE), mẫu thứ nhất, η = 0,5 ===")
    W1 = np.array([[0.2, -0.3], [0.4, 0.1]])
    b1 = np.zeros(2)
    w2 = np.array([0.5, -0.6])
    b2 = 0.0
    x, yy = X[0], y01[0]

    def fwd(W1, b1, w2, b2):
        z1 = W1 @ x + b1
        a1 = sigmoid(z1)
        z2 = np.array([w2 @ a1 + b2])
        yh = sigmoid(z2)[0]
        J = -(yy * np.log(yh) + (1 - yy) * np.log(1 - yh))
        return z1, a1, z2[0], yh, J

    z1, a1, z2, yh, J = fwd(W1, b1, w2, b2)
    d2 = yh - yy                                       # BP1
    gw2, gb2 = d2 * a1, d2                             # BP3, BP4
    d1 = (w2 * d2) * a1 * (1 - a1)                     # BP2
    gW1, gb1 = np.outer(d1, x), d1
    W1n, b1n, w2n, b2n = W1 - 0.5 * gW1, b1 - 0.5 * gb1, w2 - 0.5 * gw2, b2 - 0.5 * gb2
    Jn = fwd(W1n, b1n, w2n, b2n)[4]
    eps = 1e-6
    Wp, Wm = W1.copy(), W1.copy()
    Wp[0, 0] += eps
    Wm[0, 0] -= eps
    num = (fwd(Wp, b1, w2, b2)[4] - fwd(Wm, b1, w2, b2)[4]) / (2 * eps)
    for k, v in [("x", x), ("y", yy), ("z(1) = W(1)x + b(1)", z1), ("a(1) = σ(z(1))", a1), ("z(2)", z2),
                 ("ŷ", yh), ("J", J), ("δ(2) = ŷ − y", d2), ("∂J/∂w(2) = δ(2)·a(1)", gw2), ("∂J/∂b(2)", gb2),
                 ("δ(1) = (w(2)δ(2)) ⊙ a(1)(1 − a(1))", d1), ("∂J/∂W(1) hàng 1", gW1[0]),
                 ("∂J/∂W(1) hàng 2", gW1[1]), ("∂J/∂b(1)", gb1), ("W(1) mới hàng 1", W1n[0]),
                 ("W(1) mới hàng 2", W1n[1]), ("b(1) mới", b1n), ("w(2) mới", w2n), ("b(2) mới", b2n),
                 ("J sau cập nhật", Jn)]:
        P(f"{k}: {f4(v)}")
    P(f"Kiểm chứng ∂J/∂w(1)_11: giải tích = {gW1[0, 0]:.8f}, sai phân hữu hạn (ε = 1e-6) = {num:.8f}, "
      f"chênh lệch = {abs(gW1[0, 0] - num):.2e}")

    # ================= B7.3: PCA và LDA trên 6 mẫu × 2 đặc trưng
    P("\n=== B7.3 PCA (hiệp phương sai chia n − 1) ===")
    m = X.mean(axis=0)
    Xc = X - m
    S = Xc.T @ Xc / 5
    vals, vecs = np.linalg.eigh(S)
    o = np.argsort(vals)[::-1]
    vals, vecs = vals[o], vecs[:, o]
    for j in range(2):
        if vecs[np.argmax(np.abs(vecs[:, j])), j] < 0:
            vecs[:, j] *= -1
    P("véc tơ trung bình m =", f4(m))
    P("ma trận hiệp phương sai S =", f4(S))
    P("trị riêng λ1, λ2 =", f4(vals))
    P("véc tơ riêng v1 =", f4(vecs[:, 0]), " v2 =", f4(vecs[:, 1]))
    P("tỉ lệ phương sai giải thích =", f4(vals / vals.sum()))
    P("tọa độ chiếu của mẫu 1: (x − m)·v1, (x − m)·v2 =", f4(Xc[0] @ vecs))

    P("\n=== B7.3 LDA hai lớp ===")
    mp, mn = X[ypm == 1].mean(axis=0), X[ypm == -1].mean(axis=0)
    A, B = X[ypm == 1] - mp, X[ypm == -1] - mn
    Sw = A.T @ A + B.T @ B
    reg = ""
    if abs(np.linalg.det(Sw)) < 1e-10:
        Sw = Sw + 1e-3 * np.eye(2)
        reg = " (S_W suy biến -> cộng 1e-3·I)"
    wl = np.linalg.solve(Sw, mp - mn)
    wl = wl / np.linalg.norm(wl)
    P("m+ =", f4(mp), " m− =", f4(mn))
    P("S_W =", f4(Sw), reg)
    P("det(S_W) =", f"{np.linalg.det(Sw):.4f}")
    P("w = S_W⁻¹(m+ − m−) / ||·|| =", f4(wl))
    P("giá trị chiếu wᵀx của 6 mẫu =", f4(X @ wl))

    (TAB_DIR.parent / "hand_calc_output.txt").write_text("\n".join(lines), encoding="utf-8")
    return {"features": (f1, f2), "idx": idx}


if __name__ == "__main__":
    run()
