"""Chỉ số đánh giá, bootstrap, kiểm định DeLong, hiệu chỉnh xác suất (SSM) và chi phí."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, log_loss, brier_score_loss

from config import C_FN, C_FP, SEED


def ks_stat(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.max(tpr - fpr))


def metrics(y, p, prob=True):
    """Bộ chỉ số của đề 2: AUC (chính), Gini, KS, log-loss, Brier (khi p là xác suất)."""
    auc = roc_auc_score(y, p)
    out = {"AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(y, p)}
    if prob:
        pc = np.clip(p, 1e-12, 1 - 1e-12)
        out["LogLoss"] = log_loss(y, pc)
        out["Brier"] = brier_score_loss(y, pc)
    return out


def cost(y, p, tau, cfn=C_FN, cfp=C_FP):
    """Chi phí = cfn * FN + cfp * FP khi can thiệp các khách có p >= tau."""
    flag = p >= tau
    fn = np.sum((y == 1) & ~flag)
    fp = np.sum((y == 0) & flag)
    return cfn * fn + cfp * fp, int(fn), int(fp)


def best_threshold(y, p, cfn=C_FN, cfp=C_FP):
    """Ngưỡng làm chi phí nhỏ nhất (quét mọi giá trị p xuất hiện) - chỉ dùng trên tập kiểm định."""
    grid = np.unique(np.r_[0.0, np.quantile(p, np.linspace(0, 1, 1001)), 1.0])
    costs = [cost(y, p, t, cfn, cfp)[0] for t in grid]
    j = int(np.argmin(costs))
    return float(grid[j]), grid, np.array(costs)


def bootstrap_auc(y, p, n_boot=1000, seed=SEED):
    """Khoảng tin cậy 95% của AUC bằng bootstrap phần trăm (lấy mẫu lại có hoàn lại)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], p[i]))
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals


def paired_bootstrap(y, p1, p2, n_boot=1000, seed=SEED):
    """Bootstrap ghép cặp cho hiệu AUC(p1) - AUC(p2): cùng chỉ số mẫu cho cả hai mô hình."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p_two = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return float(roc_auc_score(y, p1) - roc_auc_score(y, p2)), float(lo), float(hi), float(min(p_two, 1.0))


def _midrank(x):
    """Hạng trung bình (xử lý giá trị trùng) - dùng cho DeLong."""
    J = np.argsort(x)
    Z = x[J]
    n = len(x)
    T = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[J] = T
    return out


def delong_test(y, p1, p2):
    """Kiểm định DeLong (1988) cho hai AUC tương quan (cùng tập kiểm tra).

    Cài đặt theo Sun & Xu (2014), 'Fast implementation of DeLong's algorithm'.
    Trả về (AUC1, AUC2, z, p-value hai phía).
    """
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for p in (p1, p2):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.r_[p[pos], p[neg]])
        auc = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)
        v10.append(1.0 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.array(v01)), np.cov(np.array(v10))
    S = sx / m + sy / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], float(z), float(2 * stats.norm.sf(abs(z)))


def ssm(y, p, n=50):
    """Phương pháp làm trơn sau sắp xếp (Sorting Smoothing Method) của Yeh & Lien (2009).

    Sắp xếp theo PD dự báo tăng dần; PD "thực" P_i = (Y_{i-n} + ... + Y_{i+n}) / (2n + 1);
    bỏ n mẫu ở mỗi đầu; hồi quy tuyến tính P_i = A + B * PD_i, báo cáo R^2, A, B.
    """
    o = np.argsort(p, kind="mergesort")
    ps, ys = p[o], y[o].astype(float)
    k = 2 * n + 1
    real = np.convolve(ys, np.ones(k) / k, mode="valid")     # độ dài N - 2n
    pred = ps[n:len(ps) - n]
    res = stats.linregress(pred, real)
    return {"R2": res.rvalue ** 2, "A": res.intercept, "B": res.slope}, pred, real


def reliability(y, p, n_bins=10):
    """Biểu đồ độ tin cậy theo nhóm phân vị của PD dự báo."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    mp = np.array([p[b == k].mean() for k in range(len(edges) - 1)])
    my = np.array([y[b == k].mean() for k in range(len(edges) - 1)])
    return mp, my
