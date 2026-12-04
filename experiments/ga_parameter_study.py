"""
experiments/ga_parameter_study.py
--------------------------------
Kịch bản thực nghiệm độc lập khảo sát:
1. Tổ hợp toán tử lai ghép & đột biến của GA:
   - Crossover: Uniform vs. Two-point
   - Mutation : Random Resetting vs. Swap
2. Độ nhạy tham số GA (One-Factor-At-a-Time - OFAT):
   - Xác suất lai ghép Pc  in GA_PARAM_STUDY_PC  = (0.6, 0.7, 0.8, 0.9)
   - Xác suất đột biến Pm in GA_PARAM_STUDY_PM  = (0.01, 0.05, 0.1, 0.2) (Individual-level)
   - Kích thước giải đấu k in GA_PARAM_STUDY_K  = (2, 3, 5)
3. Tùy chọn khảo sát lưới đầy đủ (Full-factorial Grid: Pc x Pm x k).

Lưu ý phương pháp luận:
- Thí nghiệm này chạy ĐỘC LẬP với 180 lượt benchmark chính thức (GA cơ sở vs WOA cơ sở).
- Mỗi lượt chạy tuân thủ đúng ngân sách 10,000 NFE (50 + 199 * 50) qua run_ga().
- Độ lệch chuẩn sử dụng Sample Standard Deviation (chia n - 1).

Cách chạy từ thư mục gốc dự án:
    python -m experiments.ga_parameter_study
    python -m experiments.ga_parameter_study --mode all --dataset medium --seeds 30
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Hỗ trợ chạy trực tiếp: python experiments/ga_parameter_study.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.genetic import run_ga
from core.config import (
    BENCHMARK_DATASETS,
    BENCHMARK_SEEDS,
    GA_CROSSOVER_TYPE,
    GA_ELITE_COUNT,
    GA_MUTATION_TYPE,
    GA_PARAM_STUDY_K,
    GA_PARAM_STUDY_PC,
    GA_PARAM_STUDY_PM,
    GA_PC,
    GA_PM,
    GA_TOURNAMENT_K,
    MAX_EVALUATIONS,
    MAX_GENERATIONS,
    POPULATION_SIZE,
    PROCESSING_TIME_MAX,
    PROCESSING_TIME_MIN,
    VALID_GA_CROSSOVER_TYPES,
    VALID_GA_MUTATION_TYPES,
)
from core.problem import UPMSProblem

DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "ga_param_study"

DATASET_ORDER = ("small", "medium", "large")


@dataclass(frozen=True)
class GAConfigSpec:
    """Mô tả một cấu hình tham số/toán tử GA trong một nhóm khảo sát."""

    study_group: str
    config_id: str
    crossover_type: str
    mutation_type: str
    pc: float
    pm: float
    tournament_k: int

    def cache_key(self, dataset_name: str, seed: int, pop_size: int, max_gen: int) -> Tuple[Any, ...]:
        return (
            dataset_name,
            self.crossover_type,
            self.mutation_type,
            self.pc,
            self.pm,
            self.tournament_k,
            pop_size,
            max_gen,
            seed,
        )


def load_study_problem(dataset_name: str, data_dir: Path = DEFAULT_DATA_DIR) -> Tuple[UPMSProblem, str]:
    """
    Nạp đối tượng UPMSProblem từ file JSON trong data/.
    Nếu file JSON chưa tồn tại trên nhánh hiện tại, tự động tái tạo bằng seed chuẩn
    (42, 43, 44 ứng với small, medium, large) để đảm bảo kịch bản vẫn chạy độc lập.
    """
    if dataset_name not in BENCHMARK_DATASETS:
        raise ValueError(f"Dataset không hợp lệ: '{dataset_name}'. Chọn trong {DATASET_ORDER}.")

    spec = BENCHMARK_DATASETS[dataset_name]
    json_path = Path(data_dir) / spec["filename"]

    if json_path.is_file():
        with json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        problem = UPMSProblem.from_dict(payload)
        problem.validate_benchmark_bounds(PROCESSING_TIME_MIN, PROCESSING_TIME_MAX)
        return problem, f"json:{json_path}"

    offset = DATASET_ORDER.index(dataset_name)
    fallback_seed = 42 + offset
    problem = UPMSProblem.generate_random_instance(
        num_jobs=spec["num_jobs"],
        num_machines=spec["num_machines"],
        seed=fallback_seed,
        p_min=PROCESSING_TIME_MIN,
        p_max=PROCESSING_TIME_MAX,
    )
    return problem, f"fallback_seed:{fallback_seed}"


def build_experiment_configs(mode: str) -> List[GAConfigSpec]:
    """Tạo danh sách cấu hình khảo sát theo chế độ được chọn."""
    configs: List[GAConfigSpec] = []

    if mode in ("all", "operators"):
        for cx_type, mut_type in itertools.product(VALID_GA_CROSSOVER_TYPES, VALID_GA_MUTATION_TYPES):
            configs.append(
                GAConfigSpec(
                    study_group="operators",
                    config_id=f"op_{cx_type}_{mut_type}",
                    crossover_type=cx_type,
                    mutation_type=mut_type,
                    pc=GA_PC,
                    pm=GA_PM,
                    tournament_k=GA_TOURNAMENT_K,
                )
            )

    if mode in ("all", "sensitivity"):
        for pc in GA_PARAM_STUDY_PC:
            configs.append(
                GAConfigSpec(
                    study_group="sensitivity_pc",
                    config_id=f"pc_{pc}",
                    crossover_type=GA_CROSSOVER_TYPE,
                    mutation_type=GA_MUTATION_TYPE,
                    pc=float(pc),
                    pm=GA_PM,
                    tournament_k=GA_TOURNAMENT_K,
                )
            )
        for pm in GA_PARAM_STUDY_PM:
            configs.append(
                GAConfigSpec(
                    study_group="sensitivity_pm",
                    config_id=f"pm_{pm}",
                    crossover_type=GA_CROSSOVER_TYPE,
                    mutation_type=GA_MUTATION_TYPE,
                    pc=GA_PC,
                    pm=float(pm),
                    tournament_k=GA_TOURNAMENT_K,
                )
            )
        for k in GA_PARAM_STUDY_K:
            configs.append(
                GAConfigSpec(
                    study_group="sensitivity_k",
                    config_id=f"k_{k}",
                    crossover_type=GA_CROSSOVER_TYPE,
                    mutation_type=GA_MUTATION_TYPE,
                    pc=GA_PC,
                    pm=GA_PM,
                    tournament_k=int(k),
                )
            )

    if mode == "grid":
        for pc, pm, k in itertools.product(GA_PARAM_STUDY_PC, GA_PARAM_STUDY_PM, GA_PARAM_STUDY_K):
            configs.append(
                GAConfigSpec(
                    study_group="grid",
                    config_id=f"pc_{pc}_pm_{pm}_k_{k}",
                    crossover_type=GA_CROSSOVER_TYPE,
                    mutation_type=GA_MUTATION_TYPE,
                    pc=float(pc),
                    pm=float(pm),
                    tournament_k=int(k),
                )
            )

    if not configs:
        raise ValueError(f"Chế độ khảo sát không hợp lệ: '{mode}'.")
    return configs


def run_parameter_study(
    datasets: Sequence[str] = ("medium",),
    mode: str = "all",
    seeds: Sequence[int] = BENCHMARK_SEEDS,
    data_dir: Path = DEFAULT_DATA_DIR,
    population_size: int = POPULATION_SIZE,
    max_generations: int = MAX_GENERATIONS,
    use_cache: bool = True,
    verbose: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Thực thi tuần tự toàn bộ cấu hình khảo sát và trả về (raw_rows, summary_rows).
    """
    if type(population_size) is not int or population_size <= 1:
        raise ValueError(f"population_size phải là int > 1, nhận: {population_size}")
    if type(max_generations) is not int or max_generations <= 0:
        raise ValueError(f"max_generations phải là int > 0, nhận: {max_generations}")
    if not seeds:
        raise ValueError("Danh sách seeds không được rỗng.")

    expected_nfe = population_size + max_generations * population_size
    configs = build_experiment_configs(mode)
    total_entries = len(datasets) * len(configs) * len(seeds)

    raw_rows: List[Dict[str, Any]] = []
    cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    step = 0

    for ds_name in datasets:
        problem, source = load_study_problem(ds_name, data_dir=data_dir)
        if verbose:
            print(f"\n[Dataset: {ds_name}] {problem} (nguồn: {source})")

        for cfg in configs:
            for seed in seeds:
                step += 1
                key = cfg.cache_key(ds_name, seed, population_size, max_generations)
                if use_cache and key in cache:
                    result = cache[key]
                    cached_flag = True
                else:
                    params = {
                        "population_size": population_size,
                        "max_generations": max_generations,
                        "crossover_type": cfg.crossover_type,
                        "mutation_type": cfg.mutation_type,
                        "pc": cfg.pc,
                        "pm": cfg.pm,
                        "tournament_k": cfg.tournament_k,
                        "elite_count": GA_ELITE_COUNT,
                        "seed": seed,
                    }
                    result = run_ga(problem, params=params)
                    if result["evaluation_count"] != expected_nfe:
                        raise RuntimeError(
                            f"NFE sai lệch tại {cfg.config_id} (seed={seed}): "
                            f"{result['evaluation_count']} != {expected_nfe}"
                        )
                    if use_cache:
                        cache[key] = result
                    cached_flag = False

                raw_rows.append(
                    {
                        "study_group": cfg.study_group,
                        "dataset": ds_name,
                        "config_id": cfg.config_id,
                        "crossover_type": cfg.crossover_type,
                        "mutation_type": cfg.mutation_type,
                        "pc": cfg.pc,
                        "pm": cfg.pm,
                        "tournament_k": cfg.tournament_k,
                        "seed": seed,
                        "makespan": float(result["makespan"]),
                        "runtime": float(result["runtime"]),
                        "evaluation_count": int(result["evaluation_count"]),
                    }
                )

            if verbose:
                last_ms = [r["makespan"] for r in raw_rows[-len(seeds):]]
                tag = " (tái dùng cache baseline)" if cached_flag else ""
                print(
                    f"  [{step:4d}/{total_entries}] {cfg.study_group:14s} | {cfg.config_id:22s} | "
                    f"Best={min(last_ms):7.2f}, Mean={mean(last_ms):7.2f}{tag}"
                )

    summary_rows = summarize_study_results(raw_rows)
    return raw_rows, summary_rows


def summarize_study_results(raw_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tổng hợp Best, Worst, Mean, Median, Sample StdDev, Runtime và Success Rate theo từng cấu hình."""
    if not raw_rows:
        raise ValueError("raw_rows rỗng, không thể tổng hợp thống kê.")

    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    best_per_dataset: Dict[str, float] = {}

    for row in raw_rows:
        ds = str(row["dataset"])
        ms = float(row["makespan"])
        if ds not in best_per_dataset or ms < best_per_dataset[ds]:
            best_per_dataset[ds] = ms
        group_key = (str(row["study_group"]), ds, str(row["config_id"]))
        grouped[group_key].append(row)

    summary: List[Dict[str, Any]] = []
    for (study_group, dataset, config_id), group in grouped.items():
        first = group[0]
        makespans = [float(r["makespan"]) for r in group]
        runtimes = [float(r["runtime"]) for r in group]
        ds_best = best_per_dataset[dataset]
        hits = sum(1 for ms in makespans if abs(ms - ds_best) <= 1e-9)

        summary.append(
            {
                "study_group": study_group,
                "dataset": dataset,
                "config_id": config_id,
                "crossover_type": first["crossover_type"],
                "mutation_type": first["mutation_type"],
                "pc": first["pc"],
                "pm": first["pm"],
                "tournament_k": first["tournament_k"],
                "runs": len(group),
                "Best": min(makespans),
                "Worst": max(makespans),
                "Mean": mean(makespans),
                "Median": median(makespans),
                "Sample StdDev": stdev(makespans) if len(makespans) > 1 else 0.0,
                "Success Rate (%)": 100.0 * hits / len(group),
                "Runtime Mean": mean(runtimes),
                "Runtime Sample StdDev": stdev(runtimes) if len(runtimes) > 1 else 0.0,
                "Mean NFE": mean(int(r["evaluation_count"]) for r in group),
            }
        )

    return summary


def save_csv(rows: Sequence[Dict[str, Any]], path: Path) -> Path:
    """Lưu danh sách dict ra file CSV với encoding utf-8-sig để mở trực tiếp trên Excel."""
    if not rows:
        raise ValueError(f"Không có dữ liệu để ghi ra {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def print_summary_table(summary_rows: Sequence[Dict[str, Any]]) -> None:
    """In bảng tóm tắt kết quả khảo sát ra console theo từng nhóm."""
    print("\n" + "=" * 102)
    print("BẢNG TỔNG HỢP KHẢO SÁT TOÁN TỬ & ĐỘ NHẠY THAM SỐ GA")
    print("=" * 102)
    header = (
        f"{'Nhóm':14s} | {'Dataset':6s} | {'Cấu hình':22s} | "
        f"{'Best':7s} | {'Mean':8s} | {'StdDev':7s} | {'Worst':7s} | {'Time(s)':7s}"
    )
    print(header)
    print("-" * 102)
    for row in summary_rows:
        print(
            f"{row['study_group']:14s} | {row['dataset']:6s} | {row['config_id']:22s} | "
            f"{row['Best']:7.2f} | {row['Mean']:8.2f} | {row['Sample StdDev']:7.2f} | "
            f"{row['Worst']:7.2f} | {row['Runtime Mean']:7.4f}"
        )
    print("=" * 102)


def _parse_seeds(raw_seeds: Optional[str], num_seeds: Optional[int]) -> List[int]:
    if raw_seeds:
        seeds = [int(s.strip()) for s in raw_seeds.split(",") if s.strip()]
        if not seeds or any(s <= 0 for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Danh sách --seed-list phải gồm các số nguyên dương phân biệt.")
        return seeds
    if num_seeds is not None:
        if num_seeds <= 0:
            raise ValueError("--seeds phải > 0.")
        return list(range(1, num_seeds + 1))
    return list(BENCHMARK_SEEDS)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Khảo sát toán tử và độ nhạy tham số (Pc, Pm, k) của GA cho bài toán UPMS."
    )
    parser.add_argument(
        "--mode",
        choices=("all", "operators", "sensitivity", "grid"),
        default="all",
        help="Chế độ khảo sát: all (toán tử + OFAT Pc/Pm/k), operators, sensitivity, hoặc grid.",
    )
    parser.add_argument(
        "--dataset",
        choices=("small", "medium", "large", "all"),
        default="medium",
        help="Quy mô bài toán khảo sát (mặc định: medium).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Số lượng seed [1..N] (mặc định: toàn bộ 30 seeds trong core.config.BENCHMARK_SEEDS).",
    )
    parser.add_argument(
        "--seed-list",
        type=str,
        default=None,
        help="Danh sách seed tùy chỉnh phân tách bởi dấu phẩy, ví dụ: 1,2,3,4,5.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Thư mục chứa dữ liệu JSON (mặc định: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Thư mục lưu CSV kết quả (mặc định: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=POPULATION_SIZE,
        help=f"Kích thước quần thể (mặc định: {POPULATION_SIZE}).",
    )
    parser.add_argument(
        "--max-gen",
        type=int,
        default=MAX_GENERATIONS,
        help=f"Số thế hệ sau khởi tạo (mặc định: {MAX_GENERATIONS} -> {MAX_EVALUATIONS} NFE).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Tắt tái dùng kết quả baseline trùng nhau giữa các nhóm khảo sát.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Ẩn log tiến trình chi tiết từng cấu hình.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    datasets = DATASET_ORDER if args.dataset == "all" else (args.dataset,)
    seeds = _parse_seeds(args.seed_list, args.seeds)

    raw_rows, summary_rows = run_parameter_study(
        datasets=datasets,
        mode=args.mode,
        seeds=seeds,
        data_dir=args.data_dir,
        population_size=args.pop_size,
        max_generations=args.max_gen,
        use_cache=not args.no_cache,
        verbose=not args.quiet,
    )

    raw_path = save_csv(raw_rows, args.output_dir / "ga_param_study_raw.csv")
    summary_path = save_csv(summary_rows, args.output_dir / "ga_param_study_summary.csv")

    print_summary_table(summary_rows)
    print(f"Đã lưu dữ liệu thô   : {raw_path}")
    print(f"Đã lưu bảng tổng hợp : {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
