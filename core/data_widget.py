from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QVBoxLayout, QWidget,
)

from core.config import BENCHMARK_DATASETS
from core.dataset_loader import (
    generate_problem, load_matrix_csv, load_problem, load_standard_problem, save_problem,
)
from core.problem import UPMSProblem


class DataWidget(QWidget):
    problemChanged = pyqtSignal(object)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._problem: Optional[UPMSProblem] = None
        self._source = ""
        self._init_ui()
        self.select_standard("small")

    # ---------------- giao diện ----------------
    def _init_ui(self) -> None:
        group = QGroupBox("Dữ liệu bài toán UPMS")

        self.combo = QComboBox()
        for key, spec in BENCHMARK_DATASETS.items():
            self.combo.addItem(
                f"{key.capitalize()} ({spec['num_jobs']} job × {spec['num_machines']} máy)", key)
        self.combo.currentIndexChanged.connect(
            lambda _: self.select_standard(self.combo.currentData()))

        self.seed_box = QSpinBox()
        self.seed_box.setRange(0, 2_147_483_647)
        self.seed_box.setValue(42)
        btn_gen = QPushButton("Sinh ngẫu nhiên")
        btn_gen.clicked.connect(self.generate_random)
        btn_load = QPushButton("Nạp file...")
        btn_load.clicked.connect(self.load_file)
        btn_save = QPushButton("Lưu .json")
        btn_save.clicked.connect(self.save_file)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Quy mô:"))
        row1.addWidget(self.combo, 1)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Seed:"))
        row2.addWidget(self.seed_box)
        row2.addWidget(btn_gen)
        row2.addStretch(1)
        row2.addWidget(btn_load)
        row2.addWidget(btn_save)

        box = QVBoxLayout(group)
        box.addLayout(row1)
        box.addLayout(row2)

        self.info = QLabel("Chưa có dữ liệu")
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        lay = QVBoxLayout(self)
        lay.addWidget(group)
        lay.addWidget(self.info)
        lay.addWidget(self.table, 1)

    # ---------------- API cho main_window ----------------
    def get_problem(self) -> UPMSProblem:
        if self._problem is None:
            raise RuntimeError("Chưa có dữ liệu bài toán.")
        return self._problem

    def get_selected_matrix(self) -> np.ndarray:
        """Bản sao ma trận P shape (M, N); sửa kết quả trả về không ảnh hưởng widget."""
        return np.array(self.get_problem().processing_times, dtype=float)

    # ---------------- thao tác ----------------
    def select_standard(self, name: str) -> None:
        self._guard(lambda: load_standard_problem(name), f"Bộ chuẩn {name}")

    def generate_random(self) -> None:
        cur = self._problem
        n, m = (cur.num_jobs, cur.num_machines) if cur else (10, 3)
        seed = self.seed_box.value()
        self._guard(lambda: generate_problem(n, m, seed=seed),
                    f"Ngẫu nhiên (seed={seed})")

    def load_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn file dữ liệu", "", "Dữ liệu UPMS (*.json *.csv)")
        if not path:
            return
        loader = load_matrix_csv if path.lower().endswith(".csv") else load_problem
        self._guard(lambda: loader(path), Path(path).name)

    def save_file(self) -> None:
        if self._problem is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Lưu dữ liệu", "upms_data.json", "JSON (*.json)")
        if path:
            try:
                save_problem(self._problem, path)
            except OSError as exc:
                QMessageBox.warning(self, "Lỗi lưu file", str(exc))

    # ---------------- nội bộ ----------------
    def _guard(self, make_problem, source: str) -> None:
        """Nạp dữ liệu; nếu lỗi thì báo người dùng và giữ nguyên dữ liệu cũ."""
        try:
            problem = make_problem()
        except Exception as exc:  # file sai định dạng, ngoài miền [10, 100], ...
            QMessageBox.warning(self, "Lỗi nạp dữ liệu", str(exc))
            return
        self._set_problem(problem, source)

    def _set_problem(self, problem: UPMSProblem, source: str) -> None:
        self._problem, self._source = problem, source
        m, n = problem.num_machines, problem.num_jobs
        self.info.setText(f"{source}: {n} công việc × {m} máy (P có shape {m}×{n}, hàng = máy)")
        self.table.setRowCount(m)
        self.table.setColumnCount(n)
        self.table.setVerticalHeaderLabels([f"M{i}" for i in range(m)])
        self.table.setHorizontalHeaderLabels([f"J{j}" for j in range(n)])
        for i, row in enumerate(problem.processing_times):
            for j, val in enumerate(row):
                item = QTableWidgetItem(f"{val:g}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        self.problemChanged.emit(problem)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = DataWidget()
    w.resize(760, 420)
    w.show()
    sys.exit(app.exec())

