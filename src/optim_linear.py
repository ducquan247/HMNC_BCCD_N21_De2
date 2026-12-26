"""B3 - Hồi quy logistic tự cài đặt bằng NumPy (chương 1).

Mô hình : p = sigma(x̃ · w̃), với x̃ = (x, 1), w̃ = (w, b)   (b ở phần tử cuối)
Mất mát : J(w̃) = (1/n) * sum_i BCE(y_i, p_i) + (lambda/2) * ||w||^2   (không phạt b)   (4.1)
Gradient: dJ/dw̃ = (1/n) * X̃^T (p - y) + lambda * (w, 0)                               (4.2)

Bộ tối ưu (theo slide chương 1):
  GD/SGD/mini-batch : w̃ <- w̃ - eta * g                    (cỡ lô = n / 1 / B)
  Momentum          : v <- beta*v + eta*g ; w̃ <- w̃ - v
  Nesterov          : v <- beta*v + eta*g(w̃ - beta*v) ; w̃ <- w̃ - v
  Adam              : m, s trung bình mũ + hiệu chỉnh chệch
"""
import numpy as np


def add_bias(X):
    """Véc tơ mở rộng x̃ = (x, 1): cột 1 đặt ở CUỐI (quy ước của đề, mục B4.1)."""
    return np.hstack([X, np.ones((X.shape[0], 1))])


def sigmoid(z):
    """Sigmoid ổn định số: tách hai trường hợp z >= 0 và z < 0."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_loss(w, Xt, y, lam=0.0, sw=None):
    """Hàm mất mát (4.1). Tính qua log(1+e^{-|z|}) để không tràn số.

    sw: trọng số mẫu (tùy chọn) - BCE có trọng số lớp; khi đó lấy trung bình có trọng số.
    """
    z = Xt @ w
    # -[y log p + (1-y) log(1-p)] = log(1 + e^z) - y z
    l = np.logaddexp(0.0, z) - y * z
    data = np.mean(l) if sw is None else np.sum(sw * l) / np.sum(sw)
    return data + 0.5 * lam * np.dot(w[:-1], w[:-1])


def bce_grad(w, Xt, y, lam=0.0, sw=None):
    """Gradient (4.2)."""
    r = sigmoid(Xt @ w) - y
    if sw is None:
        g = Xt.T @ r / len(y)
    else:
        g = Xt.T @ (sw * r) / np.sum(sw)
    g[:-1] += lam * w[:-1]
    return g


def predict_proba(w, X):
    return sigmoid(add_bias(X) @ w)


def train_logreg(X, y, method="minibatch", eta=0.1, epochs=50, batch=64, lam=1e-3,
                 beta=0.9, momentum=False, nesterov=False, adam=False, seed=0,
                 w0=None, sw=None, log_every=None, max_updates=None, tol=None, f_star=None):
    """Huấn luyện hồi quy logistic.

    method   : 'gd' (theo lô, cả tập), 'sgd' (1 mẫu), 'minibatch' (batch mẫu)
    log_every: ghi J trên toàn tập huấn luyện sau mỗi log_every lần cập nhật
               (mặc định: mỗi epoch)
    tol,f_star: dừng sớm khi J - f_star <= tol (dùng cho thí nghiệm B3.2)
    Trả về (w̃, hist) với hist = list (số lần cập nhật, J).
    """
    rng = np.random.default_rng(seed)
    Xt = add_bias(X)
    n, d = Xt.shape
    w = np.zeros(d) if w0 is None else w0.astype(float).copy()
    v = np.zeros(d)
    m, s = np.zeros(d), np.zeros(d)
    b1, b2, eps = 0.9, 0.999, 1e-8
    bs = n if method == "gd" else 1 if method == "sgd" else batch
    steps_per_epoch = int(np.ceil(n / bs))
    if log_every is None:
        log_every = steps_per_epoch
    hist = [(0, bce_loss(w, Xt, y, lam, sw))]
    t = 0
    for ep in range(epochs):
        idx = np.arange(n) if method == "gd" else rng.permutation(n)   # xáo trộn mỗi epoch
        for st in range(0, n, bs):
            b = idx[st:st + bs]
            Xb, yb = Xt[b], y[b]
            swb = None if sw is None else sw[b]
            if nesterov:
                g = bce_grad(w - beta * v, Xb, yb, lam, swb)       # nhìn trước một bước
                v = beta * v + eta * g
                w = w - v
            elif momentum:
                g = bce_grad(w, Xb, yb, lam, swb)
                v = beta * v + eta * g
                w = w - v
            elif adam:
                g = bce_grad(w, Xb, yb, lam, swb)
                tt = t + 1
                m = b1 * m + (1 - b1) * g
                s = b2 * s + (1 - b2) * g * g
                mh, sh = m / (1 - b1 ** tt), s / (1 - b2 ** tt)
                w = w - eta * mh / (np.sqrt(sh) + eps)
            else:
                g = bce_grad(w, Xb, yb, lam, swb)
                w = w - eta * g
            t += 1
            if t % log_every == 0:
                J = bce_loss(w, Xt, y, lam, sw)
                hist.append((t, J))
                if not np.isfinite(J) or J > 1e6:                 # phân kỳ
                    return w, hist
                if tol is not None and J - f_star <= tol:
                    return w, hist
            if max_updates is not None and t >= max_updates:
                return w, hist
    if hist[-1][0] != t:
        hist.append((t, bce_loss(w, Xt, y, lam, sw)))
    return w, hist


def grad_check_logreg(w, Xt, y, lam, eps=1e-6, sw=None):
    """Kiểm tra gradient bằng sai phân trung tâm; trả về sai số tương đối."""
    g = bce_grad(w, Xt, y, lam, sw)
    num = np.zeros_like(w)
    for k in range(len(w)):
        e = np.zeros_like(w)
        e[k] = eps
        num[k] = (bce_loss(w + e, Xt, y, lam, sw) - bce_loss(w - e, Xt, y, lam, sw)) / (2 * eps)
    return np.linalg.norm(num - g) / (np.linalg.norm(num) + np.linalg.norm(g)), g, num


def hessian_condition(X, lam=0.0):
    """Số điều kiện của Hessian tại w̃ = 0: H = 0,25 * X̃^T X̃ / n + lambda*I."""
    Xt = add_bias(X)
    H = 0.25 * Xt.T @ Xt / len(Xt)
    H[:-1, :-1] += lam * np.eye(H.shape[0] - 1)
    ev = np.linalg.eigvalsh(H)
    return ev.max() / ev.min(), ev.max(), ev.min()
