"""B6 - Đặc trưng: tiền xử lý, đặc trưng mới, Fisher, WoE/IV, PCA, LDA.

Quy tắc chống rò rỉ: mọi đại lượng "học" từ dữ liệu (ngưỡng cắt ngoại lai,
trung bình, độ lệch chuẩn, ranh giới nhóm WoE, giá trị WoE, PCA, LDA) chỉ
được tính bằng .fit() trên tập huấn luyện, rồi .transform() cho các tập khác.
Các đặc trưng mới trong add_features() chỉ dùng thông tin trên cùng một dòng
(cùng một khách hàng) nên không cần học thống kê.
"""
import numpy as np
import pandas as pd
from scipy import linalg

from config import TARGET, PAY_COLS, BILL_COLS, PAYAMT_COLS, NUM_COLS

AMOUNT_COLS = ["LIMIT_BAL"] + BILL_COLS + PAYAMT_COLS

# ----------------------------------------------------------------------------
# 1. Đặc trưng mới có cơ sở nghiệp vụ (chỉ dùng thông tin cùng dòng)
# ----------------------------------------------------------------------------
NEW_FEATURES = {
    # tên: (công thức, ý nghĩa, biến gốc liên quan)
    "UTIL1": ("BILL_AMT1 / LIMIT_BAL", "Tỉ lệ sử dụng hạn mức tháng gần nhất", "BILL_AMT1"),
    "UTIL_MEAN": ("mean(BILL_AMT1..6) / LIMIT_BAL", "Tỉ lệ sử dụng hạn mức trung bình 6 tháng", "BILL_AMT1"),
    "PAY_RATIO1": ("min(PAY_AMT1 / BILL_AMT2, 1); =1 nếu BILL_AMT2<=0",
                   "Tỉ lệ thanh toán sao kê tháng trước (tháng gần nhất)", "PAY_AMT1"),
    "PAY_RATIO_MEAN": ("trung bình k=1..5 của min(PAY_AMTk / BILL_AMTk+1, 1)",
                       "Tỉ lệ thanh toán trung bình 5 kỳ", "PAY_AMT1"),
    "N_LATE": ("số k có PAY_k >= 1", "Số tháng chậm trả trong 6 tháng", "PAY_0"),
    "MAX_LATE": ("max(0, max_k PAY_k)", "Mức chậm trả lớn nhất (tháng)", "PAY_0"),
    "LATE_STREAK": ("số tháng liên tiếp gần nhất có PAY >= 1, tính từ tháng 9",
                    "Chuỗi chậm trả liên tiếp gần nhất", "PAY_0"),
    "BILL_SLOPE": ("hệ số góc hồi quy BILL theo tháng (4->9) / LIMIT_BAL",
                   "Xu hướng dư nợ (dương = nợ đang tăng)", "BILL_AMT1"),
    "LOG_LIMIT": ("ln(LIMIT_BAL)", "Hạn mức theo thang log (giảm lệch phải)", "LIMIT_BAL"),
    "LOG_PAYAMT_MEAN": ("ln(1 + mean(PAY_AMT1..6))", "Mức thanh toán trung bình (thang log)", "PAY_AMT1"),
    "N_PAIDFULL": ("số k có PAY_k = -1", "Số tháng trả đủ toàn bộ dư nợ", "PAY_0"),
    "N_NOCONS": ("số k có PAY_k = -2", "Số tháng không phát sinh chi tiêu", "PAY_0"),
    "AGE_DEV2": ("(AGE - 35)^2 / 100", "Độ lệch tuổi khỏi 35 (quan hệ chữ U, Hình 1.5)", "AGE"),
}


def add_features(df):
    """Trả về bản sao df có thêm 13 cột đặc trưng mới."""
    d = df.copy()
    lim = d["LIMIT_BAL"].astype(float)
    bills = d[BILL_COLS].values.astype(float)            # cột 0 = tháng 9 (gần nhất)
    pays = d[PAYAMT_COLS].values.astype(float)
    status = d[PAY_COLS].values

    d["UTIL1"] = d["BILL_AMT1"] / lim
    d["UTIL_MEAN"] = bills.mean(axis=1) / lim

    # PAY_AMTk thanh toán cho sao kê BILL_AMT(k+1) (đã kiểm chứng ở Bảng 1.6)
    ratios = np.ones((len(d), 5))
    for k in range(5):
        b = bills[:, k + 1]
        r = np.where(b > 0, pays[:, k] / np.maximum(b, 1.0), 1.0)
        ratios[:, k] = np.minimum(r, 1.0)
    d["PAY_RATIO1"] = ratios[:, 0]
    d["PAY_RATIO_MEAN"] = ratios.mean(axis=1)

    late = status >= 1
    d["N_LATE"] = late.sum(axis=1)
    d["MAX_LATE"] = np.maximum(status.max(axis=1), 0)
    streak = np.zeros(len(d), dtype=int)
    alive = np.ones(len(d), dtype=bool)
    for k in range(6):                                   # từ tháng 9 lùi về tháng 4
        alive &= late[:, k]
        streak += alive
    d["LATE_STREAK"] = streak

    t = np.arange(6)[::-1].astype(float)                 # BILL_AMT6 (tháng 4) -> t=0
    tc = t - t.mean()
    slope = (bills - bills.mean(axis=1, keepdims=True)) @ tc / (tc @ tc)
    d["BILL_SLOPE"] = slope / lim

    d["LOG_LIMIT"] = np.log(lim)
    d["LOG_PAYAMT_MEAN"] = np.log1p(pays.mean(axis=1))
    d["N_PAIDFULL"] = (status == -1).sum(axis=1)
    d["N_NOCONS"] = (status == -2).sum(axis=1)
    d["AGE_DEV2"] = (d["AGE"] - 35.0) ** 2 / 100.0
    return d


# ----------------------------------------------------------------------------
# 2. Tiền xử lý: cắt ngoại lai + z-score + one-hot (fit trên tập huấn luyện)
# ----------------------------------------------------------------------------
class Preprocessor:
    """Biến DataFrame thành ma trận số cho mô hình.

    num_cols : biến số -> cắt phân vị [q_lo, q_hi] (học trên huấn luyện) rồi z-score
    cat_cols : biến định danh -> one-hot, bỏ mức đầu tiên làm mức tham chiếu
    """

    def __init__(self, num_cols, cat_cols=(), clip=(0.005, 0.995), scale=True):
        self.num_cols, self.cat_cols = list(num_cols), list(cat_cols)
        self.clip, self.scale = clip, scale

    def fit(self, df):
        X = df[self.num_cols].astype(float)
        if self.clip is not None:
            self.lo_ = X.quantile(self.clip[0]).values
            self.hi_ = X.quantile(self.clip[1]).values
            X = X.clip(self.lo_, self.hi_, axis=1)
        self.mu_ = X.mean().values.copy()
        self.sd_ = X.std(ddof=0).values.copy()
        self.sd_[self.sd_ == 0] = 1.0
        self.levels_ = {c: sorted(df[c].unique())[1:] for c in self.cat_cols}
        self.names_ = self.num_cols + [f"{c}_{v}" for c in self.cat_cols for v in self.levels_[c]]
        return self

    def transform(self, df):
        X = df[self.num_cols].astype(float).values
        if self.clip is not None:
            X = np.clip(X, self.lo_, self.hi_)
        if self.scale:
            X = (X - self.mu_) / self.sd_
        parts = [X] + [(df[c].values[:, None] == np.array(self.levels_[c])[None, :]).astype(float)
                       for c in self.cat_cols]
        return np.hstack(parts)

    def fit_transform(self, df):
        return self.fit(df).transform(df)


BASE_NUM = NUM_COLS                                       # 20 biến số gốc
BASE_CAT = ["SEX", "EDUCATION", "MARRIAGE"]
NEW_NUM = list(NEW_FEATURES)


def make_sets(tr, va, te, which="full", exclude=()):
    """Trả về (Xtr, Xva, Xte, names) cho bộ đặc trưng 'base' hoặc 'full'."""
    num = BASE_NUM + (NEW_NUM if which == "full" else [])
    num = [c for c in num if c not in exclude and not (c == "AGE_DEV2" and "AGE" in exclude)]
    cat = [c for c in BASE_CAT if c not in exclude]
    trf, vaf, tef = (add_features(d) for d in (tr, va, te))
    pp = Preprocessor(num, cat).fit(trf)
    return pp.transform(trf), pp.transform(vaf), pp.transform(tef), pp.names_


# ----------------------------------------------------------------------------
# 3. Tiêu chí Fisher (chương 4, slide 12) và WoE/IV (chương 4, slide 45-46)
# ----------------------------------------------------------------------------
def fisher_score(x, y):
    """F = (mu1 - mu0)^2 / (s1^2 + s0^2), phương sai chia n."""
    x1, x0 = x[y == 1], x[y == 0]
    return (x1.mean() - x0.mean()) ** 2 / (x1.var() + x0.var())


class WoEBinner:
    """Phân nhóm và tính WoE cho một biến, chỉ học trên tập huấn luyện.

    WoE_k = ln(%tốt_k / %xấu_k); IV = sum_k (%tốt_k - %xấu_k) * WoE_k.
    - Biến định danh / ít giá trị: mỗi giá trị một nhóm (gộp giá trị hiếm < min_frac).
    - Biến liên tục: chia theo phân vị (n_bins), rồi gộp dần hai nhóm kề nhau
      cho đến khi WoE đơn điệu (khi monotonic=True).
    Cộng 0,5 vào số đếm để tránh chia cho 0 (làm trơn Laplace).
    """

    def __init__(self, name, kind="num", n_bins=6, monotonic=True, min_frac=0.02):
        self.name, self.kind, self.n_bins = name, kind, n_bins
        self.monotonic, self.min_frac = monotonic, min_frac

    @staticmethod
    def _woe_table(codes, y, n_groups):
        good = np.bincount(codes[y == 0], minlength=n_groups) + 0.5
        bad = np.bincount(codes[y == 1], minlength=n_groups) + 0.5
        pg, pb = good / good.sum(), bad / bad.sum()
        woe = np.log(pg / pb)
        return woe, pg, pb, good - 0.5, bad - 0.5

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        if self.kind == "cat":
            vals, cnt = np.unique(x, return_counts=True)
            keep = vals[cnt / len(x) >= self.min_frac]
            # giá trị hiếm gộp vào giá trị phổ biến gần nhất (theo số)
            self.map_ = {v: (v if v in keep else keep[np.argmin(np.abs(keep - v))]) for v in vals}
            self.groups_ = list(keep)
        else:
            qs = np.unique(np.quantile(x, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
            qs = qs[(qs >= x.min()) & (qs < x.max())]       # bỏ ranh giới làm rỗng nhóm cuối
            self.edges_ = list(qs)                          # nhóm k: (edge[k-1], edge[k]]
            if self.monotonic:
                while len(self.edges_) > 0:
                    woe = self._woe_table(self._codes(x), y, len(self.edges_) + 1)[0]
                    d = np.diff(woe)
                    sign = np.sign(np.sum(d))
                    bad = np.flatnonzero(np.sign(d) != sign)
                    if len(bad) == 0:
                        break
                    # gộp cặp vi phạm có chênh lệch WoE nhỏ nhất
                    j = bad[np.argmin(np.abs(d[bad]))]
                    del self.edges_[j]
        codes = self._codes(x)
        self.woe_, self.pg_, self.pb_, self.ng_, self.nb_ = self._woe_table(codes, y, self.n_groups)
        self.iv_ = float(np.sum((self.pg_ - self.pb_) * self.woe_))
        return self

    @property
    def n_groups(self):
        return len(self.groups_) if self.kind == "cat" else len(self.edges_) + 1

    def _codes(self, x):
        x = np.asarray(x, dtype=float)
        if self.kind == "cat":
            mapped = np.array([self.map_.get(v, self.groups_[np.argmin(np.abs(np.array(self.groups_) - v))])
                               for v in x])
            return np.searchsorted(np.array(self.groups_), mapped)
        return np.searchsorted(np.array(self.edges_), x, side="left")

    def transform(self, x):
        return self.woe_[self._codes(x)]

    def labels(self):
        if self.kind == "cat":
            return [f"= {g:g}" for g in self.groups_]
        e = self.edges_
        if not e:
            return ["tất cả"]
        out = [f"<= {e[0]:.4g}"] + [f"({e[i-1]:.4g}; {e[i]:.4g}]" for i in range(1, len(e))] + [f"> {e[-1]:.4g}"]
        return out

    def table(self):
        n = self.ng_ + self.nb_
        return pd.DataFrame({"Biến": self.name, "Nhóm": self.labels(), "Số KH": n.astype(int),
                             "Số xấu": self.nb_.astype(int), "Tỉ lệ vỡ nợ": self.nb_ / np.maximum(n, 1),
                             "%tốt": self.pg_, "%xấu": self.pb_, "WoE": self.woe_,
                             "IV thành phần": (self.pg_ - self.pb_) * self.woe_})


# loại phân nhóm cho từng biến khi tính IV / WoE
def woe_kind(col):
    if col in ("SEX", "EDUCATION", "MARRIAGE") or col in PAY_COLS or col in (
            "N_LATE", "MAX_LATE", "LATE_STREAK", "N_PAIDFULL", "N_NOCONS"):
        return "cat"
    return "num"


# Biến có quan hệ hình chữ U với rủi ro (Hình 1.5, Bảng 3.x): không ép WoE đơn điệu
U_SHAPED = {"AGE", "AGE_DEV2", "UTIL1", "UTIL_MEAN", "PAY_RATIO1", "PAY_RATIO_MEAN", "BILL_SLOPE"} | set(BILL_COLS)


def make_binner(col):
    return WoEBinner(col, woe_kind(col), monotonic=col not in U_SHAPED)


def iv_table(trf, cols, y):
    """IV của từng biến (học trên tập huấn luyện)."""
    rows = []
    for c in cols:
        b = make_binner(c).fit(trf[c].values, y)
        rows.append((c, b.iv_, b.n_groups))
    return pd.DataFrame(rows, columns=["Biến", "IV", "Số nhóm"]).sort_values("IV", ascending=False)


def iv_level(iv):
    """Thang Siddiqi (2006)."""
    return ("không có giá trị" if iv < 0.02 else "yếu" if iv < 0.1 else
            "trung bình" if iv < 0.3 else "mạnh" if iv <= 0.5 else "rất mạnh (kiểm tra rò rỉ)")


# ----------------------------------------------------------------------------
# 4. PCA tự cài đặt (trị riêng của ma trận hiệp phương sai)
# ----------------------------------------------------------------------------
class PCA_np:
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        cov = Xc.T @ Xc / (len(X) - 1)                   # chia n - 1
        vals, vecs = np.linalg.eigh(cov)                 # ma trận đối xứng -> eigh
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        # quy ước dấu: thành phần có |giá trị| lớn nhất của mỗi véc tơ riêng là dương
        signs = np.sign(vecs[np.argmax(np.abs(vecs), axis=0), np.arange(vecs.shape[1])])
        self.components_ = (vecs * signs).T              # mỗi hàng một thành phần chính
        self.explained_variance_ = vals
        self.explained_variance_ratio_ = vals / vals.sum()
        self.cov_ = cov
        return self

    def transform(self, X, k=None):
        W = self.components_[:k]
        return (np.asarray(X, dtype=float) - self.mean_) @ W.T

    def inverse_transform(self, Z, k=None):
        return Z @ self.components_[:k] + self.mean_

    def reconstruction_error(self, X, k):
        """Sai số tái tạo trung bình bình phương trên mỗi mẫu (tổng theo chiều)."""
        Z = self.transform(X, k)
        R = self.inverse_transform(Z, k)
        return float(np.mean(np.sum((np.asarray(X) - R) ** 2, axis=1)))


# ----------------------------------------------------------------------------
# 5. LDA (Fisher) tự cài đặt cho hai lớp
# ----------------------------------------------------------------------------
class LDA_np:
    """Tìm w cực đại J(w) = w^T S_B w / w^T S_W w.

    Giải bài toán trị riêng tổng quát S_B w = lambda S_W w (scipy.linalg.eigh),
    rồi kiểm chứng w song song với S_W^{-1}(m1 - m0).
    """

    def __init__(self, reg=0.0):
        self.reg = reg

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.m1_, self.m0_ = X[y == 1].mean(axis=0), X[y == 0].mean(axis=0)
        A1, A0 = X[y == 1] - self.m1_, X[y == 0] - self.m0_
        Sw = A1.T @ A1 + A0.T @ A0
        Sw = Sw + self.reg * np.eye(Sw.shape[0])
        dm = (self.m1_ - self.m0_)[:, None]
        Sb = dm @ dm.T
        vals, vecs = linalg.eigh(Sb, Sw)                  # trị riêng tổng quát, tăng dần
        w = vecs[:, -1]
        w_closed = np.linalg.solve(Sw, dm.ravel())
        w = w / np.linalg.norm(w)
        w_closed = w_closed / np.linalg.norm(w_closed)
        if w @ w_closed < 0:
            w = -w
        self.w_, self.w_closed_, self.Sw_, self.Sb_ = w, w_closed, Sw, Sb
        self.eig_ = vals[-1]
        self.cos_check_ = float(w @ w_closed)            # phải bằng 1
        # ngưỡng giữa hai trung bình chiếu (dùng khi cần phân loại cứng)
        self.thr_ = 0.5 * (self.m1_ + self.m0_) @ w
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) @ self.w_
