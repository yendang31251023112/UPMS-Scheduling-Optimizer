import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.dataset_loader import generate_standard_datasets, load_matrix_csv, load_problem, load_standard_problem
from core.summary_statistics import summarize_results
from tests.statistical_tests import build_final_table, cliffs_delta, compare_algorithms, holm_adjust


class TestNganModules(unittest.TestCase):
    def test_standard_datasets_dimensions(self):
        expected = {
            "small_10x3.json": (10, 3),
            "medium_30x5.json": (30, 5),
            "large_100x10.json": (100, 10),
        }
        for filename, (n, m) in expected.items():
            problem = load_problem(ROOT / "data" / filename)
            self.assertEqual(problem.num_jobs, n)
            self.assertEqual(problem.num_machines, m)
            self.assertEqual(len(problem.processing_times), m)
            self.assertEqual(len(problem.processing_times[0]), n)

    def test_summary_statistics(self):
        rows = [
            {"algorithm": "GA", "dataset": "small", "seed": 1, "makespan": 10,
             "runtime": 0.2, "evaluation_count": 10000},
            {"algorithm": "GA", "dataset": "small", "seed": 2, "makespan": 20,
             "runtime": 0.4, "evaluation_count": 10000},
        ]
        result = summarize_results(rows)[0]
        self.assertEqual(result["Best"], 10)
        self.assertEqual(result["Worst"], 20)
        self.assertEqual(result["Mean"], 15)
        self.assertAlmostEqual(result["Sample StdDev"], 2 ** 0.5 * 5)

    def test_success_rate_uses_best_known_across_algorithms(self):
        rows = [self._row("GA", "small", 1, 10), self._row("GA", "small", 2, 12),
                self._row("WOA", "small", 1, 12), self._row("WOA", "small", 2, 13)]
        by_alg = {r["algorithm"]: r for r in summarize_results(rows)}
        self.assertEqual(by_alg["GA"]["Success Rate (%)"], 50.0)
        self.assertEqual(by_alg["WOA"]["Success Rate (%)"], 0.0)
        self.assertEqual(by_alg["WOA"]["Best Known"], 10)

    def test_cliffs_delta(self):
        self.assertEqual(cliffs_delta([1, 2], [3, 4]), 1.0)
        self.assertEqual(cliffs_delta([3, 4], [1, 2]), -1.0)
        self.assertEqual(cliffs_delta([1, 2], [1, 2]), 0.0)

    def test_holm(self):
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[1], 0.06)
        self.assertAlmostEqual(adjusted[2], 0.06)

    def test_statistical_comparison(self):
        rows = []
        for seed in range(1, 6):
            rows.append({"algorithm": "GA", "dataset": "small", "seed": seed,
                         "makespan": 100 + seed, "runtime": 0.1, "evaluation_count": 10000})
            rows.append({"algorithm": "WOA", "dataset": "small", "seed": seed,
                         "makespan": 110 + seed, "runtime": 0.2, "evaluation_count": 10000})
        result = compare_algorithms(rows)[0]
        self.assertEqual(result["paired_n"], 5)
        self.assertIn("wilcoxon_p_holm", result)

    @staticmethod
    def _row(alg, ds, seed, ms, nfe=10000):
        return {"algorithm": alg, "dataset": ds, "seed": seed, "makespan": ms,
                "runtime": 0.1, "evaluation_count": nfe}

    def test_identical_results_give_p_one(self):
        rows = [self._row(a, "small", s, 50.0) for a in ("GA", "WOA") for s in range(1, 11)]
        r = compare_algorithms(rows)[0]
        self.assertEqual(r["mann_whitney_u_p"], 1.0)
        self.assertEqual(r["wilcoxon_p"], 1.0)
        self.assertEqual(r["better"], "tie")

    def test_duplicate_seed_rejected(self):
        rows = [self._row("GA", "small", 1, 10), self._row("GA", "small", 1, 11)]
        with self.assertRaises(ValueError):
            summarize_results(rows)
        with self.assertRaises(ValueError):
            compare_algorithms(rows)

    def test_wrong_nfe_rejected(self):
        with self.assertRaises(ValueError):
            summarize_results([self._row("GA", "small", 1, 10, nfe=3)])

    def test_holm_per_test_family(self):
        rows = []
        for ds, shift in (("small", 0), ("medium", 8), ("large", 8)):
            for s in range(1, 31):
                rows.append(self._row("GA", ds, s, 100 + (s % 7)))
                rows.append(self._row("WOA", ds, s, 100 + shift + (s % 5) + 0.01 * s))
        tests = compare_algorithms(rows)
        for t in tests:   # m = 3 dataset -> p_holm <= 3 * p thô
            self.assertLessEqual(t["mann_whitney_u_p_holm"], min(1.0, 3 * t["mann_whitney_u_p"]) + 1e-12)
        table = build_final_table(summarize_results(rows), tests)
        self.assertEqual(len(table), 6)
        self.assertIn("wilcoxon_p_holm", table[0])

    def test_load_problem_without_numpy(self):
        """load_problem() không được phụ thuộc NumPy."""
        code = ("import sys; sys.modules['numpy'] = None; "
                "from core.dataset_loader import load_problem; "
                "p = load_problem('data/small_10x3.json'); print(p.num_jobs, p.num_machines)")
        out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.split(), ["10", "3"])

    def test_default_output_dir_is_root_data(self):
        from core.dataset_loader import DEFAULT_DATA_DIR
        self.assertEqual(DEFAULT_DATA_DIR, ROOT / "data")
        with tempfile.TemporaryDirectory() as tmp:   # sinh lại phải khớp file đã chốt
            generated = generate_standard_datasets(tmp, seed=42, overwrite=True)
            for name, path in generated.items():
                a = load_problem(path).to_dict()
                b = load_problem(ROOT / "data" / path.name).to_dict()
                self.assertEqual(a, b, name)


class TestLoaderFixes(unittest.TestCase):
    def test_load_standard_problem(self):
        for name, shape in (("small", (10, 3)), ("medium", (30, 5)), ("large", (100, 10))):
            p = load_standard_problem(name)
            self.assertEqual((p.num_jobs, p.num_machines), shape)
        with self.assertRaises(ValueError):
            load_standard_problem("huge")

    def test_standard_problem_wrong_size_rejected(self):
        text = (ROOT / "data" / "medium_30x5.json").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "small_10x3.json").write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_standard_problem("small", data_dir=tmp)

    def test_csv_validates_processing_time_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, good = Path(tmp) / "bad.csv", Path(tmp) / "good.csv"
            bad.write_text("5,20\n30,40\n", encoding="utf-8")
            good.write_text("10,20\n30,100\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_matrix_csv(bad)
            self.assertEqual(load_matrix_csv(bad, validate_benchmark=False).num_jobs, 2)
            self.assertEqual(load_matrix_csv(good).num_machines, 2)

    def test_json_with_bom_loads(self):
        text = (ROOT / "data" / "small_10x3.json").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bom.json"
            path.write_text(text, encoding="utf-8-sig")
            self.assertEqual(load_problem(path).num_jobs, 10)


@unittest.skipUnless(importlib.util.find_spec("PyQt6"), "Chưa cài PyQt6")
class TestDataWidget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_auto_load_small_and_switch_all_sizes(self):
        from gui.data_widget import DataWidget
        w = DataWidget()
        self.assertEqual(w.get_selected_matrix().shape, (3, 10))   # tự nạp Small
        for index, shape in ((1, (5, 30)), (2, (10, 100)), (0, (3, 10))):
            w.dataset_combo.setCurrentIndex(index)
            self.assertEqual(w.get_selected_matrix().shape, shape)
            self.assertEqual(w.get_problem().num_machines, shape[0])

    def test_signal_and_combo_names(self):
        from gui.data_widget import DataWidget
        w = DataWidget()
        got = []
        w.problem_changed.connect(got.append)
        w.combo.setCurrentIndex(1)               # alias của dataset_combo
        self.assertIs(w.combo, w.dataset_combo)
        self.assertEqual(len(got), 1)
        self.assertFalse(hasattr(w, "problemChanged"))

    def test_missing_file_does_not_keep_previous_matrix(self):
        from gui.data_widget import DataWidget
        from unittest import mock
        from PyQt6.QtWidgets import QMessageBox
        w = DataWidget()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(QMessageBox, "critical"):
            w.data_dir = Path(tmp)
            w.dataset_combo.setCurrentIndex(1)
            with self.assertRaises(RuntimeError):
                w.get_problem()

    def test_no_duplicate_widget_in_core(self):
        self.assertFalse((ROOT / "core" / "data_widget.py").exists())


if __name__ == "__main__":
    unittest.main()
