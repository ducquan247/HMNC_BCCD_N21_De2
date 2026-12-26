# HMNC_BCCD_N21_De2 – Dự báo vỡ nợ và chấm điểm tín dụng khách hàng thẻ

Báo cáo chuyên đề học phần **Học máy nâng cao (004295)**, Trường Đại học Điện lực.
Nhóm 21, Đề 2. Mọi phép ngẫu nhiên dùng **SEED = 2026 + 21 = 2047**.

## 1. Môi trường

- Python 3.10 trở lên (nhóm chạy trên Python 3.13).
- Cài thư viện:

```bash
pip install -r requirements.txt
```

| Thư viện | Phiên bản | Vai trò |
|---|---|---|
| numpy | 2.5.3 | Toàn bộ phần tự cài đặt (GD, PLA, MLP, PCA, LDA) |
| pandas | 3.0.5 | Đọc và xử lý bảng |
| scipy | 1.18.1 | `linprog` (kiểm tra khả tách), `linalg.eigh` (LDA), kiểm định |
| scikit-learn | 1.9.1 | Chia dữ liệu, chỉ số đánh giá, mô hình đối chứng |
| matplotlib | 3.11.2 | Vẽ hình |
| xlrd | 2.0.2 | Đọc tệp `.xls` |

Không dùng autograd và không gọi mô hình có sẵn cho phần lõi.

## 2. Dữ liệu

- **Nguồn:** Default of Credit Card Clients – UCI Machine Learning Repository, mã 350.
  https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **Giấy phép:** CC BY 4.0.
- **Trích dẫn:** Yeh & Lien (2009), *Expert Systems with Applications* 36(2), 2473–2480; Yeh (2009), doi:10.24432/C55S3H.
- **Ngày tải:** 26/12/2026.
- **Tệp dùng:** `default of credit card clients.xls`, 5.539.328 byte.
- **SHA-256:** `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`

Cách lấy dữ liệu (chọn một):

```bash
python data/download_data.py      # tải, giải nén vào data/ và kiểm tra mã băm
```

Hoặc tải thủ công tệp `.zip` từ trang UCI, giải nén và đặt tệp `.xls` vào thư mục `data/`.
Không mở rồi lưu lại tệp bằng Excel, vì mã băm sẽ thay đổi.

## 3. Chạy lại toàn bộ kết quả

```bash
python run_all.py --seed 2047
```

- Thời gian trên máy của nhóm (2 nhân CPU, không GPU): khoảng **10 phút**. Thời gian từng bước được ghi trong `results/summary.json`.
- Lệnh trên xóa bộ nhớ đệm `results/cache/` rồi chạy lại từ đầu.
- Kết quả được ghi vào `results/figures/` (hình), `results/tables/` (bảng CSV), `results/summary.json` (số liệu tóm tắt) và `results/hand_calc_output.txt` (đối chiếu tính tay, Phụ lục A).

Chạy riêng từng khối, từ thư mục `src/`:

```bash
cd src
python data_prep.py          # B1
python exp_b3_linear.py      # B3
python exp_b4_perceptron.py  # B4
python exp_b6_features.py    # B6
python exp_b5_mlp.py         # B5, B4.4 (cần chạy B3, B4 trước)
python exp_final.py          # B8 (R1-R4), B9 (cần chạy B3, B4, B5 trước)
python hand_calc.py          # B7
```

## 4. Cấu trúc thư mục

```
HMNC_BCCD_N21_De2/
├── README.md, requirements.txt, run_all.py
├── data/download_data.py      tải dữ liệu, in kích thước và mã băm
├── src/
│   ├── config.py              SEED, đường dẫn, tên cột, chi phí nghiệp vụ
│   ├── plotstyle.py           kiểu vẽ, lưu hình/bảng theo số trong báo cáo
│   ├── data_prep.py           đọc, làm sạch, chia 60/20/20 phân tầng, EDA (B1)
│   ├── features.py            đặc trưng mới, tiền xử lý, Fisher, WoE/IV, PCA, LDA (B6)
│   ├── optim_linear.py        hồi quy logistic: GD, SGD, mini-batch, momentum, Nesterov, Adam (B3)
│   ├── perceptron.py          PLA, Pocket, kiểm tra khả tách bằng LP (B4)
│   ├── mlp.py                 MLP: lan truyền thuận/ngược, kiểm tra gradient, huấn luyện (B5)
│   ├── evaluate.py            chỉ số, bootstrap, DeLong, SSM, chi phí
│   ├── exp_b3_linear.py, exp_b4_perceptron.py, exp_b5_mlp.py, exp_b6_features.py
│   ├── exp_final.py           R1-R4 và đánh giá trên tập kiểm tra (B8, B9)
│   └── hand_calc.py           in kết quả đối chiếu cho Phụ lục A (B7)
└── results/figures, results/tables
```

## 5. Quy tắc chống rò rỉ dữ liệu

- Chia dữ liệu **ngẫu nhiên, phân tầng theo nhãn, 60/20/20** (SEED = 2047). Mỗi khách hàng chỉ thuộc một tập. 35 dòng trùng lặp hoàn toàn đã bị bỏ trước khi chia.
- Chỉ học trên **tập huấn luyện**: ngưỡng cắt ngoại lai, z-score, one-hot, ranh giới nhóm và giá trị WoE, PCA, LDA, chọn đặc trưng.
- Chọn siêu tham số và ngưỡng quyết định trên **tập kiểm định**.
- **Tập kiểm tra** chỉ dùng một lần, trong `exp_final.py`, để báo cáo kết quả cuối.

## 6. Ánh xạ tệp kết quả với báo cáo

| Tệp | Nội dung | Tạo bởi |
|---|---|---|
| `Hinh_1_1` … `Hinh_1_6`, `Bang_1_1` … `Bang_1_7` | EDA, từ điển dữ liệu, chia dữ liệu | `data_prep.run_eda` |
| `Hinh_3_1` … `Hinh_3_5`, `Bang_3_1` … `Bang_3_10` | Đặc trưng, PCA, LDA, chọn đặc trưng, so sánh bộ đặc trưng | `exp_b6_features.run` |
| `Hinh_4_1` … `Hinh_4_4`, `Bang_4_1` … `Bang_4_6` | GD, SGD, mini-batch, momentum, tốc độ học, chuẩn hóa | `exp_b3_linear.run` |
| `Hinh_4_5` … `Hinh_4_7`, `Bang_4_7` … `Bang_4_9` | PLA, Pocket, khả tách, bất biến η, vùng quyết định | `exp_b4_perceptron.run` |
| `Bang_4_10` | So sánh perceptron – logistic – MLP (B4.4) | `exp_b5_mlp.run` |
| `Hinh_5_1` … `Hinh_5_3`, `Bang_5_1` … `Bang_5_9` | Kiểm tra gradient, kiến trúc, kích hoạt, khởi tạo, bộ tối ưu, L2, đối chứng sklearn | `exp_b5_mlp.run` |
| `Hinh_6_1` … `Hinh_6_4`, `Bang_6_1` … `Bang_6_13` | WoE/IV, thẻ điểm, SSM, chi phí, kết quả kiểm tra, kiểm định, giải thích, công bằng, phân tích lỗi, PSI | `exp_final.run` |
| `Bang_A_1` … `Bang_A_3`, `hand_calc_output.txt` | Tính tay đối chiếu (Phụ lục A) | `hand_calc.run` |

> Lưu ý: tên tệp giữ số hiệu gốc theo khối thí nghiệm; một số hình/bảng phụ không đưa vào báo cáo nên số hình/bảng trong báo cáo có thể khác tên tệp. Bảng D.1 (Phụ lục D của báo cáo) ghi đối chiếu đầy đủ "số trong báo cáo → tệp → hàm tạo ra".
