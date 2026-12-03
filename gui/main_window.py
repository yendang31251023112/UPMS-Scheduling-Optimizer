"""
main_window.py - Cửa sổ chính tích hợp GA, WOA và dữ liệu UPMS.
TV3 (Lâm): dùng dữ liệu thật, chạy thuật toán trong QThread.
Chạy từ thư mục gốc dự án: python -m gui.main_window
"""
from __future__ import annotations

import sys
from typing import Any, Callable

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QGroupBox, QLabel, QComboBox, QPushButton, QTabWidget,
    QTableWidget, QTableWidgetItem, QMessageBox, QStackedWidget,
    QProgressBar, QHeaderView,
)

from algorithms.genetic import run_ga
from algorithms.whale import run_woa
from core.problem import validate_result_contract
from gui.gantt_chart import GanttChart
from gui.convergence_chart import ConvergenceChart
from gui.ga_widget import GAWidget
from gui.woa_widget import WOAWidget
from gui.data_widget import DataWidget


class AlgorithmWorker(QThread):
    """Chạy thuật toán ở luồng nền; chỉ gửi signal, không thao tác trực tiếp UI."""
    finished_ok = pyqtSignal(str, dict)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str, float)

    def __init__(
        self,
        algorithm_name: str,
        run_fn: Callable[..., dict],
        problem: Any,
        params: dict,
    ) -> None:
        super().__init__()
        self.algorithm_name = algorithm_name
        self.run_fn = run_fn
        self.problem = problem
        self.params = params

    def _on_progress(self, generation: int, best_makespan: float, assignment: list) -> None:
        # Phần trăm tiến độ chỉ là ước lượng theo số thế hệ/vòng lặp.
        total = max(1, int(self.params.get("max_generations", 199)))
        percent = min(100.0, max(0.0, generation / total * 100.0))
        self.progress.emit(
            f"{self.algorithm_name}: vòng {generation}/{total} — "
            f"Makespan tốt nhất {best_makespan:.2f}",
            percent,
        )

    def run(self) -> None:
        try:
            result = self.run_fn(
                self.problem,
                self.params,
                callback=self._on_progress,
            )
            validate_result_contract(result, self.problem)
            self.finished_ok.emit(self.algorithm_name, result)
        except Exception as exc:
            self.failed.emit(f"{self.algorithm_name}: {type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("UPMS Scheduling Optimizer — GA & WOA")
        self.resize(1280, 820)
        self.results: dict[str, dict] = {}
        self.worker: AlgorithmWorker | None = None

        # Khối cấu hình thuật toán.
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems(["GA", "WOA"])
        self.ga_widget = GAWidget()
        self.woa_widget = WOAWidget()
        self.param_stack = QStackedWidget()
        self.param_stack.addWidget(self.ga_widget)
        self.param_stack.addWidget(self.woa_widget)
        self.algorithm_combo.currentIndexChanged.connect(self.param_stack.setCurrentIndex)

        self.btn_run = QPushButton("Chạy thuật toán")
        self.btn_run.clicked.connect(self.on_run)
        self.status_label = QLabel("Sẵn sàng.")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        control_box = QGroupBox("Điều khiển thuật toán")
        control_layout = QVBoxLayout(control_box)
        control_layout.addWidget(QLabel("Thuật toán:"))
        control_layout.addWidget(self.algorithm_combo)
        control_layout.addWidget(self.param_stack)
        control_layout.addWidget(self.btn_run)
        control_layout.addWidget(self.status_label)
        control_layout.addWidget(self.progress_bar)

        # Widget dữ liệu có sẵn chức năng chọn Small/Medium/Large, nạp JSON,
        # tạo ma trận và hiển thị ma trận P.
        self.data_widget = DataWidget()

        # Kết quả.
        self.summary_label = QLabel("Chưa có kết quả.")
        self.assignment_table = QTableWidget(0, 2)
        self.assignment_table.setHorizontalHeaderLabels(["Công việc", "Máy được giao"])
        self.assignment_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        result_page = QWidget()
        result_layout = QVBoxLayout(result_page)
        result_layout.addWidget(self.summary_label)
        result_layout.addWidget(self.assignment_table)

        self.gantt_chart = GanttChart()
        self.convergence_chart = ConvergenceChart()

        self.tabs = QTabWidget()
        self.tabs.addTab(self.data_widget, "Dữ liệu")
        self.tabs.addTab(result_page, "Kết quả")
        self.tabs.addTab(self.gantt_chart, "Biểu đồ Gantt")
        self.tabs.addTab(self.convergence_chart, "Đồ thị hội tụ")

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(control_box, 1)
        layout.addWidget(self.tabs, 3)
        self.setCentralWidget(central)

    def _current_params(self) -> dict:
        if self.algorithm_combo.currentText() == "GA":
            return self.ga_widget.get_params()
        return self.woa_widget.get_params()

    def on_run(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return

        try:
            problem = self.data_widget.get_problem()
        except Exception as exc:
            QMessageBox.warning(self, "Chưa có dữ liệu", str(exc))
            self.tabs.setCurrentWidget(self.data_widget)
            return

        name = self.algorithm_combo.currentText()
        run_fn = run_ga if name == "GA" else run_woa
        params = self._current_params()

        self.btn_run.setEnabled(False)
        self.algorithm_combo.setEnabled(False)
        self.status_label.setText(f"Đang chạy {name}...")
        self.progress_bar.setValue(0)

        self.worker = AlgorithmWorker(name, run_fn, problem, params)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished_ok.connect(self.on_done)
        self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()

    def on_progress(self, message: str, percent: float) -> None:
        self.status_label.setText(message)
        self.progress_bar.setValue(int(percent))

    def on_done(self, algorithm_name: str, result: dict) -> None:
        self.results[algorithm_name] = result
        self.status_label.setText(f"{algorithm_name} hoàn thành.")
        self.progress_bar.setValue(100)

        self.summary_label.setText(
            f"Thuật toán: {algorithm_name}  |  "
            f"Makespan: {result['makespan']:.2f}  |  "
            f"Runtime: {result['runtime']:.3f} giây  |  "
            f"NFE: {result['evaluation_count']}"
        )

        assignment = result["assignment"]
        self.assignment_table.setRowCount(len(assignment))
        for job_id, machine_id in enumerate(assignment):
            self.assignment_table.setItem(job_id, 0, QTableWidgetItem(f"Job {job_id}"))
            self.assignment_table.setItem(
                job_id, 1, QTableWidgetItem(f"Máy {machine_id}")
            )

        problem = self.data_widget.get_problem()
        self.gantt_chart.plot(
            result["schedule"], problem.num_machines, result["makespan"]
        )
        curves = {
            name: data["convergence"] for name, data in self.results.items()
        }
        self.convergence_chart.plot_many(curves)
        self.tabs.setCurrentIndex(1)

    def on_error(self, message: str) -> None:
        self.status_label.setText("Có lỗi khi chạy thuật toán.")
        QMessageBox.critical(self, "Lỗi thực thi", message)

    def on_worker_finished(self) -> None:
        self.btn_run.setEnabled(True)
        self.algorithm_combo.setEnabled(True)
        self.worker = None

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.quit()
            self.worker.wait()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
