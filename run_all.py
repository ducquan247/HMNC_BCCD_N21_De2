"""Chạy lại TOÀN BỘ kết quả của báo cáo bằng một lệnh.

    python run_all.py              # SEED = 2026 + 21 = 2047 (Nhóm 21)
    python run_all.py --seed 2047

Thứ tự: B1 (EDA) -> B3 -> B4 -> B6 -> B5 (kèm B4.4) -> B8/B9 (R1-R4, tập kiểm tra) -> B7 (tính tay).
Kết quả: results/figures/*.png, results/tables/*.csv, results/summary.json, results/hand_calc_output.txt
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=2047)
args = ap.parse_args()
os.environ["HMNC_SEED"] = str(args.seed)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

cache = ROOT / "results" / "cache"
if cache.exists():
    shutil.rmtree(cache)                                  # chạy lại từ đầu, không dùng kết quả cũ

import numpy as np                                        # noqa: E402
import data_prep, exp_b3_linear, exp_b4_perceptron, exp_b6_features, exp_b5_mlp, exp_final, hand_calc  # noqa


def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if hasattr(o, "to_dict"):
        return to_json(o.to_dict(orient="records") if hasattr(o, "columns") else o.to_dict())
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, (int, float, str, bool)) or o is None:
        return o
    return str(o)


t0 = time.time()
summary, timing = {"seed": args.seed}, {}
steps = [("B1_EDA", lambda: data_prep.run_eda(verbose=False)),
         ("B3_linear", lambda: exp_b3_linear.run(verbose=False)),
         ("B4_perceptron", lambda: exp_b4_perceptron.run(verbose=False)),
         ("B6_features", lambda: exp_b6_features.run(verbose=False)),
         ("B5_mlp", lambda: exp_b5_mlp.run(verbose=False)),
         ("B8_B9_final", lambda: exp_final.run(verbose=False)),
         ("B7_hand_calc", hand_calc.run)]
for name, fn in steps:
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Đang chạy {name} ...", flush=True)
    res = fn()
    timing[name] = round(time.time() - t, 1)
    keep = {k: v for k, v in res.items() if k not in ("main", "lda", "w_logreg")}
    summary[name] = keep
    print(f"    xong sau {timing[name]} s", flush=True)

summary["timing_s"] = timing
summary["total_minutes"] = round((time.time() - t0) / 60, 2)
with open(ROOT / "results" / "summary.json", "w", encoding="utf-8") as f:
    json.dump(to_json(summary), f, ensure_ascii=False, indent=1)
print(f"Hoàn tất toàn bộ sau {summary['total_minutes']} phút. Xem results/.")
