# ĐỒ ÁN MÔN HỌC TRÍ TUỆ NHÂN TẠO

**Đề tài:** Giải quyết bài toán Lập lịch máy song song không đồng nhất (**UPMS** – $R_m \parallel C_{\max}$) bằng **Giải thuật Di truyền (GA)** và **Thuật toán Bầy Cá voi (WOA)**

---

## 1. Cấu trúc thư mục dự án

```text
Project/
├── core/                               # Thành phần lõi dùng chung & hợp đồng dữ liệu
│   ├── __init__.py
│   ├── config.py                       # Cấu hình tập trung (NFE, seeds, tham số GA/WOA, datasets)
│   ├── problem.py                      # Lớp UPMSProblem (Makespan, lịch Gantt) & validate_result_contract
│   ├── evaluator.py                    # Lớp Evaluator khóa cứng trần 10.000 NFE, chặn ép kiểu ngầm
│   ├── dataset_loader.py               # Đọc/sinh/lưu bộ dữ liệu JSON và CSV theo schema chuẩn
│   └── summary_statistics.py           # Tổng hợp thống kê (Best, Worst, Mean, Median, Sample StdDev, SR, Runtime)
├── algorithms/                         # Cài đặt thuật toán tối ưu hóa
│   ├── __init__.py
│   ├── genetic.py                      # GeneticAlgorithm & run_ga (hỗ trợ Uniform/Two-point, Resetting/Swap)
│   └── whale.py                        # clamping_floor_mapping & run_woa (WOA nguyên bản)
├── gui/                                # Giao diện đồ họa PyQt6 & trực quan hóa Matplotlib
│   ├── __init__.py
│   ├── main_window.py                  # Cửa sổ chính MainWindow & luồng chạy nền AlgorithmWorker (QThread)
│   ├── data_widget.py                  # Nạp bộ chuẩn, sinh ngẫu nhiên, mở JSON/CSV và xem ma trận P
│   ├── ga_widget.py                    # Form cấu hình tham số GA (hỗ trợ khóa chuẩn Benchmark)
│   ├── woa_widget.py                   # Form cấu hình tham số WOA
│   ├── gantt_chart.py                  # Vẽ biểu đồ Gantt và vạch Makespan
│   └── convergence_chart.py            # Vẽ đồ thị hội tụ so sánh các thuật toán
├── data/                               # Bộ dữ liệu thực nghiệm chuẩn (shape M × N)
│   ├── small_10x3.json                 # 10 công việc × 3 máy
│   ├── medium_30x5.json                # 30 công việc × 5 máy
│   └── large_100x10.json               # 100 công việc × 10 máy
├── experiments/                        # Kịch bản khảo sát tham số GA độc lập
│   ├── __init__.py
│   ├── ga_parameter_study.py           # So sánh 4 tổ hợp toán tử & độ nhạy OFAT (Pc, Pm, k) trên bộ Medium
├── tests/                              # Kiểm thử tự động & kiểm định thống kê
│   ├── __init__.py
│   ├── test_core.py                    # 44 unit tests kiểm thử config, UPMSProblem, Evaluator, ResultContract
│   ├── test_genetic.py                 # 13 unit tests kiểm thử toán tử và vòng đời thực thi GA
│   ├── test_ngan_modules.py            # 20 unit tests kiểm thử loader, thống kê, Holm/Cliff's delta & DataWidget
│   └── statistical_tests.py            # Kiểm định Mann–Whitney U, Wilcoxon, Holm–Bonferroni & Cliff's delta
├── results/                            # Kết quả CSV và biểu đồ sau thực nghiệm
│   ├── benchmark_raw.csv               # Dữ liệu thô 180 lượt benchmark chính thức
│   ├── .gitkeep
│   └── ga_param_study/                 # CSV và biểu đồ PNG từ khảo sát toán tử/tham số GA
├── benchmark_runner.py                 # Chạy tuần tự 180 lượt benchmark đối đầu GA vs WOA
├── prototype_ga.py                     # Script chạy thử nghiệm GA độc lập trên console
├── requirements.txt                    # Danh sách thư viện phụ thuộc (PyQt6, numpy, matplotlib, pandas, scipy)
└── README.md                           # Tài liệu hướng dẫn dự án
```

---

## 2. Cài đặt môi trường

Yêu cầu **Python 3.9+** (đã kiểm thử tốt trên Python 3.15). Từ thư mục gốc `Project/`:

```bash
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt môi trường ảo:
# - macOS / Linux:
source venv/bin/activate
# - Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# - Windows (Command Prompt):
.\venv\Scripts\activate.bat

# Cài đặt thư viện phụ thuộc
python -m pip install -r requirements.txt
```

---

## 3. Hướng dẫn chạy chương trình & thực nghiệm

Chạy các lệnh sau từ thư mục gốc `Project/` (trên macOS/Linux có thể thay `python` bằng `python3`):

```bash
# 1. Khởi chạy giao diện người dùng PyQt6
python -m gui.main_window

# 2. Chạy thử nghiệm GA độc lập trên console (10.000 NFE)
python prototype_ga.py

# 3. Chạy benchmark đối đầu chính thức (GA vs WOA)
python benchmark_runner.py --dry-run   # Chạy thử 5 seeds đầu trên bộ Small 
python benchmark_runner.py             # Chạy đủ 180 lượt

# 4. Tổng hợp thống kê mô tả và kiểm định giả thuyết (Mann–Whitney U, Holm, Cliff's delta)
python -m tests.statistical_tests results/benchmark_raw.csv GA WOA

# 5. Khảo sát toán tử và độ nhạy tham số GA (Pc, Pm, k)
python -m experiments.ga_parameter_study
```

---

## 4. Chạy kiểm thử tự động (Unit Tests)

```bash
python -m unittest discover -s tests -t . -v
```
