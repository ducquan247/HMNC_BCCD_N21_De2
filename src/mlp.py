"""B5 - Mạng neural nhiều lớp tự cài đặt bằng NumPy (chương 3), không dùng autograd.

Ký hiệu theo bài giảng (dạng lô, mỗi hàng một mẫu):
  A(0) = X
  Z(l) = A(l-1) W(l)^T + b(l)^T ,  A(l) = phi(Z(l))            l = 1..L      (5.1)
  Tầng ra: sigmoid + BCE (bài toán nhị phân của đề 2)
Lan truyền ngược:
  BP1  Delta(L)   = (Yhat - Y) / n
  BP2  Delta(l-1) = (Delta(l) W(l)) ⊙ phi'(Z(l-1))
  BP3  dJ/dW(l)   = Delta(l)^T A(l-1)   (+ lambda W(l) nếu có L2)
  BP4  dJ/db(l)   = tổng các hàng của Delta(l)
"""
import numpy as np
from optim_linear import sigmoid


# ---------------------------------------------------------------- kích hoạt
def _sig(z):
    return sigmoid(z)


def _dsig(z, a):
    return a * (1.0 - a)


def _tanh(z):
    return np.tanh(z)


def _dtanh(z, a):
    return 1.0 - a * a


def _relu(z):
    return np.maximum(0.0, z)


def _drelu(z, a):
    return (z > 0).astype(z.dtype)


ACT = {"sigmoid": (_sig, _dsig), "tanh": (_tanh, _dtanh), "relu": (_relu, _drelu)}


class MLP:
    def __init__(self, sizes, act="relu", init="he", lam=0.0, seed=0, const=0.5, dtype=np.float64):
        """sizes = [d0, d1, ..., dL], dL = 1 (xác suất vỡ nợ)."""
        self.sizes, self.act, self.lam, self.dtype = list(sizes), act, lam, dtype
        self.f, self.df = ACT[act]
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            if init == "zero":
                W = np.zeros((n_out, n_in))
            elif init == "const":
                W = np.full((n_out, n_in), const)
            elif init == "xavier":
                W = rng.normal(0, np.sqrt(2.0 / (n_in + n_out)), (n_out, n_in))
            elif init == "he":
                W = rng.normal(0, np.sqrt(2.0 / n_in), (n_out, n_in))
            elif init == "small":
                W = rng.normal(0, 0.01, (n_out, n_in))
            else:
                raise ValueError(init)
            self.W.append(W.astype(dtype))
            self.b.append(np.zeros(n_out, dtype=dtype))      # bias = 0

    @property
    def n_params(self):
        return sum(W.size + b.size for W, b in zip(self.W, self.b))

    # ------------------------------------------------------------ lan truyền thuận
    def forward(self, X):
        A = X.astype(self.dtype)
        cache = []
        L = len(self.W)
        for l in range(L):
            Z = A @ self.W[l].T + self.b[l]
            A = sigmoid(Z) if l == L - 1 else self.f(Z)      # tầng ra sigmoid
            cache.append((Z, A))
        return A.ravel(), cache

    def predict_proba(self, X, batch=8192):
        return np.concatenate([self.forward(X[i:i + batch])[0] for i in range(0, len(X), batch)])

    def loss(self, X, y, sw=None):
        """Trung bình BCE (có trọng số nếu sw) + (lambda/2) * tổng ||W||^2 (không phạt bias)."""
        p = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)
        l = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        data = l.mean() if sw is None else np.sum(sw * l) / np.sum(sw)
        return data + 0.5 * self.lam * sum(np.sum(W * W) for W in self.W)

    # ------------------------------------------------------------ lan truyền ngược
    def backward(self, X, y, cache, sw=None):
        n, L = len(y), len(self.W)
        Yhat = cache[-1][1]
        r = Yhat - y.reshape(-1, 1)                                   # BP1: dJ/dZ(L) = yhat - y
        Delta = r / n if sw is None else r * sw.reshape(-1, 1) / np.sum(sw)
        gW, gb = [None] * L, [None] * L
        for l in range(L - 1, -1, -1):
            A_prev = X if l == 0 else cache[l - 1][1]
            gW[l] = Delta.T @ A_prev + self.lam * self.W[l]            # BP3 (+ L2)
            gb[l] = Delta.sum(axis=0)                                 # BP4
            if l > 0:
                Zp, Ap = cache[l - 1]
                Delta = (Delta @ self.W[l]) * self.df(Zp, Ap)         # BP2
        return gW, gb

    # ------------------------------------------------------------ kiểm tra gradient
    def grad_check(self, X, y, eps=1e-6):
        """Sai phân trung tâm cho MỌI tham số; trả về sai số tương đối theo từng ma trận."""
        _, cache = self.forward(X)
        gW, gb = self.backward(X, y, cache)
        rows, all_num, all_ana = [], [], []
        for l in range(len(self.W)):
            for name, P, G in ((f"W({l + 1})", self.W[l], gW[l]), (f"b({l + 1})", self.b[l], gb[l])):
                num = np.zeros_like(P)
                for idx in np.ndindex(P.shape):
                    old = P[idx]
                    P[idx] = old + eps
                    jp = self.loss(X, y)
                    P[idx] = old - eps
                    jm = self.loss(X, y)
                    P[idx] = old
                    num[idx] = (jp - jm) / (2 * eps)
                err = np.linalg.norm(num - G) / (np.linalg.norm(num) + np.linalg.norm(G) + 1e-300)
                rows.append((name, P.shape, err))
                all_num.append(num.ravel())
                all_ana.append(G.ravel())
        a, b = np.concatenate(all_num), np.concatenate(all_ana)
        total = np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b))
        return rows, total

    # ------------------------------------------------------------ tiện ích
    def get_params(self):
        return [W.copy() for W in self.W], [b.copy() for b in self.b]

    def set_params(self, params):
        self.W = [W.copy() for W in params[0]]
        self.b = [b.copy() for b in params[1]]

    def layer_grad_norms(self, X, y):
        """Chuẩn gradient theo W của từng tầng (đo hiện tượng gradient biến mất)."""
        _, cache = self.forward(X)
        gW, _ = self.backward(X, y, cache)
        return [float(np.linalg.norm(g - self.lam * W)) for g, W in zip(gW, self.W)]


def train_mlp(model, Xtr, ytr, Xva=None, yva=None, opt="momentum", eta=0.05, beta=0.9,
              epochs=60, batch=128, patience=None, seed=0, sw=None, verbose=False, auc_fn=None):
    """Huấn luyện mini-batch. opt in {'sgd', 'momentum', 'nesterov', 'adam'}.

    patience: số epoch không cải thiện mất mát kiểm định thì dừng sớm và khôi phục
              tham số tốt nhất (None = không dừng sớm).
    Trả về history: dict các list theo epoch.
    """
    rng = np.random.default_rng(seed)
    n = len(ytr)
    vW = [np.zeros_like(W) for W in model.W]
    vb = [np.zeros_like(b) for b in model.b]
    mW = [np.zeros_like(W) for W in model.W]
    mb = [np.zeros_like(b) for b in model.b]
    sW = [np.zeros_like(W) for W in model.W]
    sb = [np.zeros_like(b) for b in model.b]
    b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_auc": []}
    best, best_loss, wait = None, np.inf, 0

    def log(ep):
        hist["epoch"].append(ep)
        hist["train_loss"].append(model.loss(Xtr, ytr, sw))
        if Xva is not None:
            hist["val_loss"].append(model.loss(Xva, yva))
            if auc_fn is not None:
                hist["val_auc"].append(auc_fn(yva, model.predict_proba(Xva)))

    log(0)
    for ep in range(1, epochs + 1):
        idx = rng.permutation(n)
        for st in range(0, n, batch):
            bi = idx[st:st + batch]
            Xb, yb = Xtr[bi], ytr[bi]
            swb = None if sw is None else sw[bi]
            if opt == "nesterov":                       # tính gradient tại điểm nhìn trước
                saved = model.get_params()
                model.W = [W - beta * v for W, v in zip(model.W, vW)]
                model.b = [b - beta * v for b, v in zip(model.b, vb)]
                _, cache = model.forward(Xb)
                gW, gb = model.backward(Xb, yb, cache, swb)
                model.set_params(saved)
            else:
                _, cache = model.forward(Xb)
                gW, gb = model.backward(Xb, yb, cache, swb)
            t += 1
            for l in range(len(model.W)):
                if opt == "sgd":
                    model.W[l] -= eta * gW[l]
                    model.b[l] -= eta * gb[l]
                elif opt in ("momentum", "nesterov"):
                    vW[l] = beta * vW[l] + eta * gW[l]
                    vb[l] = beta * vb[l] + eta * gb[l]
                    model.W[l] -= vW[l]
                    model.b[l] -= vb[l]
                elif opt == "adam":
                    mW[l] = b1 * mW[l] + (1 - b1) * gW[l]
                    mb[l] = b1 * mb[l] + (1 - b1) * gb[l]
                    sW[l] = b2 * sW[l] + (1 - b2) * gW[l] ** 2
                    sb[l] = b2 * sb[l] + (1 - b2) * gb[l] ** 2
                    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
                    model.W[l] -= eta * (mW[l] / c1) / (np.sqrt(sW[l] / c2) + eps)
                    model.b[l] -= eta * (mb[l] / c1) / (np.sqrt(sb[l] / c2) + eps)
        log(ep)
        if verbose:
            print(ep, round(hist["train_loss"][-1], 4), round(hist["val_loss"][-1], 4) if hist["val_loss"] else "")
        if not np.isfinite(hist["train_loss"][-1]):
            break
        if patience is not None and Xva is not None:
            if hist["val_loss"][-1] < best_loss - 1e-5:
                best_loss, best, wait = hist["val_loss"][-1], model.get_params(), 0
                hist["best_epoch"] = ep
            else:
                wait += 1
                if wait >= patience:
                    break
    if patience is not None and best is not None:
        model.set_params(best)
    return hist
