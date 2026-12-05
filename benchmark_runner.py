"""
benchmark_runner.py
-------------------
Kịch bản thực thi thực nghiệm đối đầu tuần tự giữa GA và WOA (mặc định 180 lượt chạy):
    - 2 thuật toán: GA cơ sở vs WOA cơ sở
    - 3 bộ dữ liệu: Small (10x3), Medium (30x5), Large (100x10)
    - 30 lần chạy độc lập mỗi cấu hình (seeds 1..30)
    => Tổng cộng: 2 x 3 x 30 = 180 runs.

Hỗ trợ:
- Đồng bộ 6 cột bắt buộc ('algorithm', 'dataset', 'seed', 'makespan', 'runtime', 'evaluation_count')
  cùng cột bổ sung 'assignment' cho các module thống kê.
- Sử dụng core.dataset_loader.load_problem() khi đọc file JSON từ data/.
- Truyền initial_population cho WOA khi chạy ghép cặp hoặc khảo sát.
- Chế độ --dry-run: chạy thử 5 seed đầu tiên trên bộ Small (10 lượt) và xuất ra results/test_benchmark.csv.
"""

import argparse
import csv
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from algorithms.genetic import run_ga
from algorithms.whale import run_woa
from core.config import (
    BENCHMARK_DATASETS,
    BENCHMARK_SEEDS,
    GA_CROSSOVER_TYPE,
    GA_ELITE_COUNT,
    GA_MUTATION_TYPE,
    GA_PC,
    GA_PM,
    GA_TOURNAMENT_K,
    MAX_EVALUATIONS,
    MAX_GENERATIONS,
    POPULATION_SIZE,
    PROCESSING_TIME_MAX,
    PROCESSING_TIME_MIN,
    WOA_A_MAX,
    WOA_A_MIN,
    WOA_B,
)
from core.dataset_loader import load_problem
from core.problem import UPMSProblem

DATASET_FALLBACK_SEEDS = {
    "small": 42,
    "medium": 43,
    "large": 44,
}

CSV_COLUMNS = [
    "algorithm",
    "dataset",
    "seed",
    "makespan",
    "runtime",
    "evaluation_count",
    "assignment",
]


def load_benchmark_problem(dataset_name: str, data_dir: str = "data") -> UPMSProblem:
    """
    Nạp bài toán UPMS từ thư mục data/ (JSON) thông qua load_problem() để kiểm tra biên [10, 100];
    nếu chưa có file JSON thì sinh tái lập theo thông số chuẩn trong BENCHMARK_DATASETS.
    """
    if dataset_name not in BENCHMARK_DATASETS:
        raise ValueError(f"Dataset không hợp lệ: {dataset_name}. Chọn một trong {list(BENCHMARK_DATASETS.keys())}")

    info = BENCHMARK_DATASETS[dataset_name]
    json_path = os.path.join(data_dir, info["filename"])

    if os.path.isfile(json_path):
        return load_problem(json_path)

    return UPMSProblem.generate_random_instance(
        num_jobs=info["num_jobs"],
        num_machines=info["num_machines"],
        seed=DATASET_FALLBACK_SEEDS.get(dataset_name, 42),
        p_min=PROCESSING_TIME_MIN,
        p_max=PROCESSING_TIME_MAX,
    )


def run_benchmark(
    datasets: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    output_csv: str = "results/benchmark_raw.csv",
    data_dir: str = "data",
    initial_populations: Optional[Dict[tuple, np.ndarray]] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Chạy benchmark tuần tự cho GA và WOA trên các bộ dữ liệu và danh sách seed."""
    target_datasets = datasets or list(BENCHMARK_DATASETS.keys())
    target_seeds = seeds or list(BENCHMARK_SEEDS)

    records: List[Dict[str, Any]] = []
    total_runs = 2 * len(target_datasets) * len(target_seeds)
    run_idx = 0

    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for ds_name in target_datasets:
        problem = load_benchmark_problem(ds_name, data_dir=data_dir)
        if verbose:
            print(f"\n[Dataset: {ds_name.upper()} - {problem.num_jobs} jobs x {problem.num_machines} machines]")

        for seed in target_seeds:
            # 1. Chạy GA cơ sở
            run_idx += 1
            ga_params = {
                "population_size": POPULATION_SIZE,
                "max_generations": MAX_GENERATIONS,
                "pc": GA_PC,
                "pm": GA_PM,
                "tournament_k": GA_TOURNAMENT_K,
                "elite_count": GA_ELITE_COUNT,
                "crossover_type": GA_CROSSOVER_TYPE,
                "mutation_type": GA_MUTATION_TYPE,
                "seed": seed,
            }
            ga_res = run_ga(problem, params=ga_params)
            records.append(
                {
                    "algorithm": "GA",
                    "dataset": ds_name,
                    "seed": seed,
                    "makespan": float(ga_res["makespan"]),
                    "runtime": round(float(ga_res["runtime"]), 6),
                    "evaluation_count": int(ga_res["evaluation_count"]),
                    "assignment": json.dumps(ga_res["assignment"]),
                }
            )
            if verbose:
                print(
                    f"  ({run_idx:3d}/{total_runs}) GA  | seed={seed:2d} "
                    f"| Makespan={ga_res['makespan']:7.2f} | NFE={ga_res['evaluation_count']} "
                    f"| Time={ga_res['runtime']:.4f}s"
                )

            # 2. Chạy WOA cơ sở (hỗ trợ truyền initial_population nếu có)
            run_idx += 1
            init_pop = None
            if initial_populations is not None:
                init_pop = initial_populations.get((ds_name, seed))

            woa_params = {
                "population_size": POPULATION_SIZE,
                "max_generations": MAX_GENERATIONS,
                "max_evaluations": MAX_EVALUATIONS,
                "b": WOA_B,
                "a_max": WOA_A_MAX,
                "a_min": WOA_A_MIN,
                "seed": seed,
                "initial_population": init_pop,
            }
            woa_res = run_woa(problem, params=woa_params)
            records.append(
                {
                    "algorithm": "WOA",
                    "dataset": ds_name,
                    "seed": seed,
                    "makespan": float(woa_res["makespan"]),
                    "runtime": round(float(woa_res["runtime"]), 6),
                    "evaluation_count": int(woa_res["evaluation_count"]),
                    "assignment": json.dumps(woa_res["assignment"]),
                }
            )
            if verbose:
                print(
                    f"  ({run_idx:3d}/{total_runs}) WOA | seed={seed:2d} "
                    f"| Makespan={woa_res['makespan']:7.2f} | NFE={woa_res['evaluation_count']} "
                    f"| Time={woa_res['runtime']:.4f}s"
                )

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    if verbose:
        print(f"\nĐã lưu {len(records)} dòng kết quả vào: {output_csv}")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy benchmark đối đầu GA vs WOA cho bài toán UPMS.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy thử nhanh 5 seed đầu tiên trên bộ Small và xuất ra results/test_benchmark.csv.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn file CSV xuất kết quả (mặc định: results/benchmark_raw.csv hoặc results/test_benchmark.csv khi dry-run).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Thư mục chứa các file dữ liệu JSON (mặc định: data).",
    )
    args = parser.parse_args()

    if args.dry_run:
        out_path = args.output or os.path.join("results", "test_benchmark.csv")
        print("=== CHẠY THỬ BENCHMARK (DRY-RUN: SMALL, 5 SEEDS ĐẦU TIÊN) ===")
        run_benchmark(
            datasets=["small"],
            seeds=[1, 2, 3, 4, 5],
            output_csv=out_path,
            data_dir=args.data_dir,
        )
    else:
        out_path = args.output or os.path.join("results", "benchmark_raw.csv")
        print("=== CHẠY BENCHMARK CHÍNH THỨC (180 LƯỢT: GA vs WOA) ===")
        run_benchmark(
            datasets=list(BENCHMARK_DATASETS.keys()),
            seeds=list(BENCHMARK_SEEDS),
            output_csv=out_path,
            data_dir=args.data_dir,
        )


if __name__ == "__main__":
    main()
