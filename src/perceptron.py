"""B4 - Thuật toán học perceptron (PLA), Pocket và kiểm tra khả tách tuyến tính (chương 2).

Quy ước (mục B4.1 của đề):
  - nhãn y ∈ {+1 (vỡ nợ), -1 (không vỡ nợ)}
  - véc tơ mở rộng x̃ = (x, 1), w̃ = (w, b), khởi tạo w̃ = 0
  - g(x) = w̃ · x̃ ; mẫu sai khi y·g <= 0 (kể cả g = 0)
  - quy tắc cập nhật trên mẫu sai: w̃ <- w̃ + eta * y * x̃
  - duyệt mẫu theo thứ tự cho trước (order='fixed') hoặc xáo trộn mỗi epoch theo hạt giống
  - dừng khi một epoch không còn mẫu sai (hội tụ) hoặc hết max_epochs
  - Pocket: sau mỗi lần cập nhật, nếu w̃ mới có số lỗi trên toàn tập huấn luyện
    nhỏ hơn số lỗi của w̃ đang giữ trong "túi" thì thay w̃ trong túi
"""
import numpy as np
from scipy.optimize import linprog
from optim_linear import add_bias


def n_errors(w, Xt, y):
    return int(np.count_nonzero(y * (Xt @ w) <= 0))


def _n_errors32(w, Xt32, y32):
    """Đếm lỗi nhanh bằng float32 (chỉ dùng để so sánh trong Pocket)."""
    return int(np.count_nonzero(y32 * (Xt32 @ w.astype(np.float32)) <= 0))


def pla(X, y, max_epochs=30, eta=1.0, order="shuffle", seed=0, pocket=True, w0=None):
    """Trả về dict: w (PLA cuối), w_pocket, errors/epoch của cả hai, số lần cập nhật."""
    Xt = add_bias(X).astype(np.float64)
    n, d = Xt.shape
    w = np.zeros(d) if w0 is None else w0.copy()
    rng = np.random.default_rng(seed)
    Xt32, y32 = Xt.astype(np.float32), y.astype(np.float32)
    best_w, best_err = w.copy(), n_errors(w, Xt, y)
    hist = {"epoch": [0], "err_pla": [n_errors(w, Xt, y)], "err_pocket": [best_err], "updates": [0]}
    updates = 0
    for ep in range(1, max_epochs + 1):
        idx = np.arange(n) if order == "fixed" else rng.permutation(n)
        changed = False
        for i in idx:
            if y[i] * (Xt[i] @ w) <= 0:                     # mẫu sai (kể cả g = 0)
                w = w + eta * y[i] * Xt[i]
                updates += 1
                changed = True
                if pocket:
                    e = _n_errors32(w, Xt32, y32)
                    if e < best_err:
                        best_err, best_w = e, w.copy()
        hist["epoch"].append(ep)
        hist["err_pla"].append(n_errors(w, Xt, y))
        hist["err_pocket"].append(n_errors(best_w, Xt, y))
        hist["updates"].append(updates)
        if not changed:                                     # hội tụ: tách hoàn toàn
            break
    return {"w": w, "w_pocket": best_w, "hist": hist, "converged": not changed}


def score(w, X):
    """Điểm g(x) = w̃ · x̃ (dùng làm điểm xếp hạng để tính AUC)."""
    return add_bias(X) @ w


def check_separable_lp(X, y):
    """Bài toán khả thi [3, §8.6.1]: tìm w̃ sao cho y_i (w̃ · x̃_i) >= 1 với mọi i.

    linprog với hàm mục tiêu 0. status = 0: khả thi (tách được tuyến tính);
    status = 2: không khả thi (không tách được).
    """
    Xt = add_bias(X)
    A_ub = -(y[:, None] * Xt)
    b_ub = -np.ones(len(y))
    res = linprog(c=np.zeros(Xt.shape[1]), A_ub=A_ub, b_ub=b_ub,
                  bounds=[(None, None)] * Xt.shape[1], method="highs")
    return res.status, res.message


def max_separable_violation_lp(X, y):
    """Bài toán LP nới lỏng: min sum xi_i s.t. y_i w̃·x̃_i >= 1 - xi_i, xi >= 0.

    Tổng vi phạm tối thiểu > 0 khẳng định định lượng là không tách được;
    trả về (tổng xi, số mẫu có xi > 1 tức bị phân loại sai bởi nghiệm LP).
    """
    Xt = add_bias(X)
    n, d = Xt.shape
    c = np.r_[np.zeros(d), np.ones(n)]
    from scipy.sparse import hstack, identity, csr_matrix
    A_ub = hstack([csr_matrix(-(y[:, None] * Xt)), -identity(n)]).tocsr()
    res = linprog(c, A_ub=A_ub, b_ub=-np.ones(n),
                  bounds=[(None, None)] * d + [(0, None)] * n, method="highs")
    xi = res.x[d:]
    return res.fun, int(np.sum(xi > 1)), res.x[:d]
