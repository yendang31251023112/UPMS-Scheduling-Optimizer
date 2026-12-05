"""
main_window.py - Cửa sổ chính tích hợp GA, WOA và dữ liệu UPMS.
TV3 (Lâm): dùng dữ liệu thật, chạy thuật toán trong QThread.
Chạy từ thư mục gốc dự án: python -m gui.main_window
"""
from __future__ import annotations

import os
import sys
from typing import Any, Callable

# Cho phép bấm nút Run trong VS Code (chạy thẳng file này): thêm thư mục gốc dự án vào đường dẫn tìm module.
if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtCore import QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QGroupBox, QLabel, QComboBox, QPushButton, QTabWidget,
    QTableWidget, QTableWidgetItem, QMessageBox, QStackedWidget,
    QProgressBar, QHeaderView, QSpinBox,
)

from algorithms.genetic import run_ga
from algorithms.whale import run_woa
from gui.gantt_chart import GanttChart
from gui.convergence_chart import ConvergenceChart
from gui.ga_widget import GAWidget
from gui.woa_widget import WOAWidget
from gui.data_widget import DataWidget


class RunCancelled(Exception):
    """Dùng để dừng thuật toán giữa chừng khi người dùng bấm "Dừng"."""


class AlgorithmWorker(QThread):
    """Chạy thuật toán ở luồng nền; chỉ gửi signal, không thao tác trực tiếp UI."""
    finished_ok = pyqtSignal(str, dict)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()
    progress = pyqtSignal(str, float)      # (thông báo, phần trăm)
    point = pyqtSignal(int, float)         # (thế hệ, Makespan tốt nhất) -> vẽ đồ thị hội tụ thời gian thực

    def __init__(
        self,
        algorithm_name: str,
        run_fn: Callable[..., dict],
        problem: Any,
        params: dict,
        delay_ms: int = 0,
    ) -> None:
        super().__init__()
        self.algorithm_name = algorithm_name
        self.run_fn = run_fn
        self.problem = problem
        self.params = dict(params)
        self.delay_ms = delay_ms
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def _on_progress(self, generation: int, best_makespan: float, assignment: list) -> None:
        if self._stop_requested:
            raise RunCancelled()
        # Phần trăm tiến độ chỉ là ước lượng theo số thế hệ/vòng lặp.
        total = max(1, int(self.params.get("max_generations", 199)))
        percent = min(100.0, max(0.0, generation / total * 100.0))
        self.progress.emit(
            f"{self.algorithm_name}: vòng {generation}/{total} — "
            f"Makespan tốt nhất {best_makespan:.2f}",
            percent,
        )
        self.point.emit(int(generation), float(best_makespan))
        if self.delay_ms > 0:
            self.msleep(self.delay_ms)     # chỉ để mắt kịp nhìn; thời gian trong callback không tính vào runtime

    def run(self) -> None:
        try:
            # Gọi bằng TÊN tham số callback. run_ga/run_woa tự kiểm tra result theo đúng cấu hình đang chạy.
            result = self.run_fn(self.problem, self.params, callback=self._on_progress)
            self.finished_ok.emit(self.algorithm_name, result)
        except RunCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(f"{self.algorithm_name}: {type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("UPMS Scheduling Optimizer — GA & WOA")
        self.resize(1280, 820)
        self.results: dict[str, dict] = {}            # kết quả của bộ dữ liệu HIỆN TẠI
        self.worker: AlgorithmWorker | None = None
        self.running_problem = None                   # bài toán tại thời điểm bấm chạy
        self.running_name: str | None = None
        self.live_values: list[float] = []
        self._live_dirty = False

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
        self.btn_stop = QPushButton("Dừng")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.on_stop)
        self.chk_live = QCheckBox("Vẽ đồ thị thời gian thực (chậm lại)")
        self.chk_live.setChecked(True)
        self.chk_live.setToolTip("Mỗi thế hệ nghỉ một chút để nhìn thấy đường hội tụ chạy. "
                                 "Thời gian nghỉ KHÔNG tính vào Runtime.")
        self.spin_delay = QSpinBox()
        self.spin_delay.setRange(1, 200)
        self.spin_delay.setValue(10)
        self.spin_delay.setSuffix(" ms / thế hệ")
        self.status_label = QLabel("Sẵn sàng.")
        self.status_label.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        control_box = QGroupBox("Điều khiển thuật toán")
        control_layout = QVBoxLayout(control_box)
        control_layout.addWidget(QLabel("Thuật toán:"))
        control_layout.addWidget(self.algorithm_combo)
        control_layout.addWidget(self.param_stack)
        control_layout.addWidget(self.chk_live)
        control_layout.addWidget(self.spin_delay)
        row = QHBoxLayout()
        row.addWidget(self.btn_run)
        row.addWidget(self.btn_stop)
        control_layout.addLayout(row)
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

        # Vẽ lại đồ thị hội tụ tối đa ~20 lần/giây, tránh vẽ lại 200 lần liên tục.
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self._redraw_live)

        # Đổi bộ dữ liệu: xóa kết quả của bộ cũ.
        self.data_widget.problem_changed.connect(self.on_problem_changed)

    def _current_params(self) -> dict:
        if self.algorithm_combo.currentText() == "GA":
            return self.ga_widget.get_params()
        return self.woa_widget.get_params()

    def _set_running(self, running: bool) -> None:
        """Đang chạy: khóa nút chạy, ô chọn thuật toán, tham số và DỮ LIỆU để kết quả luôn khớp dữ liệu."""
        self.btn_run.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.algorithm_combo.setEnabled(not running)
        self.ga_widget.setEnabled(not running)
        self.woa_widget.setEnabled(not running)
        self.data_widget.setEnabled(not running)
        self.chk_live.setEnabled(not running)
        self.spin_delay.setEnabled(not running)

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
        try:
            params = self._current_params()
        except Exception as exc:
            QMessageBox.warning(self, "Tham số không hợp lệ", str(exc))
            return

        self.running_problem = problem            # ảnh chụp bài toán tại lúc bấm chạy
        self.running_name = name
        self.live_values = []
        self._live_dirty = False
        delay = self.spin_delay.value() if self.chk_live.isChecked() else 0

        self._set_running(True)
        self.status_label.setText(f"Đang chạy {name}...")
        self.progress_bar.setValue(0)

        self.worker = AlgorithmWorker(name, run_fn, problem, params, delay)
        self.worker.progress.connect(self.on_progress)
        self.worker.point.connect(self.on_point)
        self.worker.finished_ok.connect(self.on_done)
        self.worker.failed.connect(self.on_error)
        self.worker.cancelled.connect(self.on_cancelled)
        self.worker.finished.connect(self.on_worker_finished)
        self.tabs.setCurrentWidget(self.convergence_chart)    # xem đường hội tụ chạy thời gian thực
        self.timer.start()
        self.worker.start()

    def on_stop(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()
            self.status_label.setText("Đang dừng...")

    def on_progress(self, message: str, percent: float) -> None:
        self.status_label.setText(message)
        self.progress_bar.setValue(int(percent))

    def on_point(self, generation: int, best_makespan: float) -> None:
        self.live_values.append(best_makespan)
        self._live_dirty = True

    def _redraw_live(self) -> None:
        if self._live_dirty:
            self._live_dirty = False
            self._plot_convergence(include_live=True)

    def _plot_convergence(self, include_live: bool = False) -> None:
        curves = {n: r["convergence"] for n, r in self.results.items()
                  if not (include_live and n == self.running_name)}
        if include_live and self.live_values:
            curves[self.running_name] = list(self.live_values)
        if curves:
            self.convergence_chart.plot_many(curves)

    def on_done(self, algorithm_name: str, result: dict) -> None:
        self.timer.stop()
        problem = self.running_problem            # dùng đúng bài toán đã chạy, không đọc lại từ DataWidget
        try:
            current = self.data_widget.get_problem()
        except Exception:
            current = None
        if current is not problem:                # dữ liệu hiện tại đã đổi: bỏ kết quả cũ, không ghi vào trạng thái mới
            self.status_label.setText("Dữ liệu đã thay đổi, bỏ qua kết quả của lần chạy cũ.")
            return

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

        self.gantt_chart.plot(
            result["schedule"], problem.num_machines, result["makespan"],
            title=f"Biểu đồ Gantt - {algorithm_name}",
        )
        self._plot_convergence()
        self.tabs.setCurrentIndex(1)

    def on_error(self, message: str) -> None:
        self.timer.stop()
        self._plot_convergence()
        self.status_label.setText("Có lỗi khi chạy thuật toán.")
        QMessageBox.critical(self, "Lỗi thực thi", message)

    def on_cancelled(self) -> None:
        self.timer.stop()
        self._plot_convergence()
        self.status_label.setText("Đã dừng.")

    def on_worker_finished(self) -> None:
        self._set_running(False)
        self.worker = None

    def on_problem_changed(self, problem) -> None:
        """Đổi bộ dữ liệu: xóa kết quả và hình của bộ cũ để không trộn kết quả hai bộ."""
        self.results.clear()
        self.live_values = []
        self.summary_label.setText("Chưa có kết quả.")
        self.assignment_table.setRowCount(0)
        self.gantt_chart.clear_plot()
        self.convergence_chart.clear_plot()
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Đã nạp bộ dữ liệu {problem.num_jobs} việc x {problem.num_machines} máy.")

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()            # quit() không dừng được luồng đang chạy vòng lặp thuật toán
            self.worker.wait(5000)
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
