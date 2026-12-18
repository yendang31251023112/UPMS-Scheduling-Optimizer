from __future__ import annotations
from pathlib import Path
import numpy as np

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from core.config import BENCHMARK_DATASETS
from core.dataset_loader import (
    generate_problem, load_matrix_csv, load_problem, load_standard_problem, save_problem,
)


class DataWidget(QWidget):
    """API tích hợp cho main_window:
    get_selected_matrix() -> np.ndarray
    get_problem() -> UPMSProblem
    """
    problem_changed = pyqtSignal(object)

    def __init__(self, data_dir=None, parent=None):
        super().__init__(parent)
        # Mặc định: data/ ở root project, không phụ thuộc thư mục chạy.
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).resolve().parents[1] / "data"
        self._problem = None
        self._build_ui()
        self._load_if_available(0)  # Tự nạp bộ Small nếu file tồn tại

    def _build_ui(self):
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.dataset_combo = QComboBox()
        self.dataset_combo.addItem("Small (10 jobs × 3 machines)", "small")
        self.dataset_combo.addItem("Medium (30 jobs × 5 machines)", "medium")
        self.dataset_combo.addItem("Large (100 jobs × 10 machines)", "large")
        self.load_button = QPushButton("Nạp bộ dữ liệu")
        self.generate_button = QPushButton("Tạo dữ liệu mới")
        self.open_button = QPushButton("Mở file...")
        self.save_button = QPushButton("Lưu JSON...")
        row.addWidget(QLabel("Quy mô:"))
        row.addWidget(self.dataset_combo, 1)
        row.addWidget(self.load_button)
        row.addWidget(self.generate_button)
        row.addWidget(self.open_button)
        row.addWidget(self.save_button)
        layout.addLayout(row)

        self.info_label = QLabel("Chưa có dữ liệu.")
        layout.addWidget(self.info_label)
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 1)

        self.load_button.clicked.connect(self.load_selected_dataset)
        self.generate_button.clicked.connect(self.generate_selected_dataset)
        self.open_button.clicked.connect(self.open_file)
        self.save_button.clicked.connect(self.save_json)
        self.combo = self.dataset_combo   # tên cũ, giữ để tương thích
        self.dataset_combo.currentIndexChanged.connect(self._load_if_available)

    def _set_problem(self, problem):
        self._problem = problem
        matrix = np.asarray(problem.processing_times, dtype=float)
        self.table.clear()
        self.table.setRowCount(problem.num_machines)
        self.table.setColumnCount(problem.num_jobs)
        self.table.setVerticalHeaderLabels([f"Machine {i}" for i in range(problem.num_machines)])
        self.table.setHorizontalHeaderLabels([f"Job {j}" for j in range(problem.num_jobs)])
        for i in range(problem.num_machines):
            for j in range(problem.num_jobs):
                self.table.setItem(i, j, QTableWidgetItem(f"{matrix[i, j]:g}"))
        self.info_label.setText(
            f"Đã nạp {problem.num_jobs} jobs × {problem.num_machines} machines "
            f"(ma trận P: {problem.num_machines} × {problem.num_jobs})."
        )
        self.problem_changed.emit(problem)

    def _clear_problem(self, message):
        """Bỏ ma trận cũ để không chạy nhầm dữ liệu khác với quy mô đang chọn."""
        self._problem = None
        self.table.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        self.info_label.setText(message)

    def _load_standard(self, key):
        try:
            self._set_problem(load_standard_problem(key, self.data_dir))
        except Exception as exc:
            self._clear_problem("Chưa có dữ liệu.")
            QMessageBox.critical(self, "Không thể nạp dữ liệu", str(exc))

    def _load_if_available(self, index):
        key = self.dataset_combo.itemData(index)
        filename = BENCHMARK_DATASETS[key]["filename"]
        if (self.data_dir / filename).exists():
            self._load_standard(key)
        else:
            self._clear_problem(f"Chưa có file {filename}. Bấm \"Tạo dữ liệu mới\" hoặc \"Mở file...\".")

    def load_selected_dataset(self):
        self._load_standard(self.dataset_combo.currentData())

    def generate_selected_dataset(self):
        key = self.dataset_combo.currentData()
        spec = BENCHMARK_DATASETS[key]
        try:
            problem = generate_problem(spec["num_jobs"], spec["num_machines"])
            self._set_problem(problem)
        except Exception as exc:
            QMessageBox.critical(self, "Không thể tạo dữ liệu", str(exc))

    def open_file(self):
        """Mở ma trận P từ .json hoặc .csv; cả hai đều kiểm tra miền [10, 100]."""
        filename, _ = QFileDialog.getOpenFileName(
            self, "Chọn ma trận UPMS", str(self.data_dir), "Dữ liệu UPMS (*.json *.csv)"
        )
        if not filename:
            return
        loader = load_matrix_csv if filename.lower().endswith(".csv") else load_problem
        try:
            self._set_problem(loader(filename))
        except Exception as exc:
            QMessageBox.critical(self, "File không hợp lệ", str(exc))

    open_json = open_file   # tên cũ

    def save_json(self):
        if self._problem is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Lưu ma trận UPMS", str(self.data_dir / "upms_data.json"), "JSON (*.json)"
        )
        if filename:
            try:
                save_problem(self._problem, filename)
            except OSError as exc:
                QMessageBox.warning(self, "Lỗi lưu file", str(exc))

    def get_selected_matrix(self) -> np.ndarray:
        if self._problem is None:
            raise RuntimeError("Chưa nạp dữ liệu UPMS.")
        return np.asarray(self._problem.processing_times, dtype=float).copy()

    def get_problem(self):
        if self._problem is None:
            raise RuntimeError("Chưa nạp dữ liệu UPMS.")
        return self._problem

    def set_problem(self, problem):
        """Cho phép main_window hoặc test truyền trực tiếp Problem."""
        self._set_problem(problem)
