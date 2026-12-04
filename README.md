# ĐỒ ÁN TRÍ TUỆ NHÂN TẠO
## Đề tài 7: Giải quyết bài toán Lập lịch máy song song không đồng nhất (UPMS - $R||C_{\max}$) bằng Genetic Algorithm (GA) và Whale Optimization Algorithm (WOA)

---

## 1. Cấu trúc thư mục dự án

```text
Project/
├── core/                           # Thành phần cốt lõi dùng chung
│   ├── __init__.py
│   ├── config.py                   # Toàn bộ thông số kỹ thuật chuẩn (NFE, seeds, GA/WOA)
│   ├── problem.py                  # Mô hình UPMS, tính Makespan, lịch trình Gantt, validate_result_contract
│   ├── evaluator.py                # Quản lý trần 10,000 NFE công bằng cho mọi thuật toán
│   ├── dataset_loader.py           # Đọc, sinh và lưu bộ dữ liệu JSON/CSV theo schema chuẩn
│   └── summary_statistics.py       # Tổng hợp thống kê mô tả (Best, Worst, Mean, Sample StdDev, Runtime)
├── algorithms/                     # Triển khai thuật toán tối ưu
│   ├── __init__.py
│   ├── genetic.py                  # GA: Uniform/Two-point Crossover, Resetting/Swap Mutation, Tournament, Elitism
│   └── whale.py                    # WOA cơ sở nguyên bản (Mirjalili 2016) + Clamping & Floor Mapping
├── gui/                            # Giao diện người dùng PyQt6
│   ├── __init__.py
│   ├── main_window.py              # Cửa sổ chính & điều phối đa luồng QThread
│   ├── gantt_chart.py              # Biểu đồ Gantt trực quan hóa tiến độ các máy
│   ├── convergence_chart.py        # Biểu đồ đường cong hội tụ qua các thế hệ
│   ├── ga_widget.py                # Widget thiết lập & điều khiển GA (kèm tùy chỉnh toán tử)
│   ├── woa_widget.py               # Widget thiết lập & điều khiển WOA
│   └── data_widget.py              # Widget chọn, nạp và xem ma trận thời gian xử lý P
├── data/                           # Bộ dữ liệu thực nghiệm chuẩn (shape M x N)
│   ├── small_10x3.json             # Quy mô Small: 10 công việc x 3 máy
│   ├── medium_30x5.json            # Quy mô Medium: 30 công việc x 5 máy
│   └── large_100x10.json           # Quy mô Large: 100 công việc x 10 máy
├── experiments/                    # Kịch bản khảo sát độc lập
│   ├── __init__.py
│   └── ga_parameter_study.py       # Khảo sát toán tử & độ nhạy tham số (Pc, Pm, k) của GA
├── tests/                          # Kiểm thử tự động & kiểm định thống kê
│   ├── __init__.py
│   ├── test_core.py                # 44 unit tests kiểm thử gói core & hợp đồng dữ liệu
│   ├── test_genetic.py             # 13 unit tests kiểm thử Giải thuật Di truyền (GA)
│   ├── test_ngan_modules.py        # 11 unit tests kiểm thử loader, thống kê, kiểm định & DataWidget
│   └── statistical_tests.py        # Kiểm định Mann-Whitney U, Wilcoxon signed-rank & hiệu chỉnh Holm
├── results/                        # Lưu kết quả CSV từ khảo sát và benchmark thực nghiệm
├── benchmark_runner.py             # Điều phối chạy tuần tự 180 lượt benchmark chính thức (GA vs WOA)
├── prototype_ga.py                 # Script chạy thử nghiệm độc lập GA trên console (10,000 NFE)
├── .gitattributes                  # Chuẩn hóa ngắt dòng LF
├── .gitignore                      # Bỏ qua file rác cache, môi trường ảo
├── requirements.txt                # Thư viện phụ thuộc
└── README.md                       # Tài liệu hướng dẫn
```

---

## 2. Hướng dẫn cài đặt môi trường

Khuyến nghị sử dụng Python 3.9 trở lên trong môi trường ảo:

```bash
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt môi trường ảo:
# Trên macOS / Linux:
source venv/bin/activate
# Trên Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Trên Windows (Command Prompt):
.\venv\Scripts\activate.bat

# Cài đặt các thư viện cần thiết
python -m pip install -r requirements.txt
```

---

## 3. Hướng dẫn chạy chương trình & thực nghiệm

Chạy các lệnh sau từ thư mục gốc `Project/`:

```bash
# 1. Mở giao diện người dùng PyQt6
python -m gui.main_window

# 2. Chạy thử nghiệm độc lập trên console (10,000 NFE)
python prototype_ga.py
python -m algorithms.whale

# 3. Khảo sát toán tử và độ nhạy tham số GA (Pc, Pm, k)
python -m experiments.ga_parameter_study

# 4. Chạy benchmark đối đầu GA vs WOA (180 lượt: 2 thuật toán x 3 datasets x 30 seeds)
python benchmark_runner.py --dry-run   # Chạy thử 5 seeds đầu trên bộ Small
python benchmark_runner.py             # Chạy đủ 180 lượt chính thức

# 5. Tổng hợp thống kê mô tả và kiểm định Mann-Whitney U / Wilcoxon + Holm
python -m tests.statistical_tests results/benchmark_raw.csv GA WOA
```

---

## 4. Chạy kiểm thử tự động

```bash
python -m unittest discover -s tests -t . -v
```
