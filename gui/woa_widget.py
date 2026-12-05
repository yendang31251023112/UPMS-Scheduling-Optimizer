"""
gui/woa_widget.py
-----------------
Widget giao diện PyQt6 cấu hình tham số cho Thuật toán Bầy Cá voi (WOA).

Giao tiếp với TV3 (Lâm):
- Cung cấp phương thức: woa_widget.get_params() -> dict
- Cung cấp phương thức: woa_widget.reset_to_defaults() -> None
- Cung cấp phương thức: woa_widget.set_params(dict) -> None
"""

from typing import Any, Dict, Optional

from core.config import (
    MAX_GENERATIONS,
    POPULATION_SIZE,
    WOA_A_MAX,
    WOA_A_MIN,
    WOA_B,
)

try:
    from PyQt6.QtCore import Qt, pyqtSignal
    from PyQt6.QtWidgets import (
        QCheckBox,
        QDoubleSpinBox,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )
    _HAS_PYQT6 = True
except ImportError:
    _HAS_PYQT6 = False
    QWidget = object  # type: ignore


class WOAWidget(QWidget):
    """
    Widget cấu hình tham số Thuật toán Bầy Cá voi (WOA).

    Cung cấp giao diện đồ họa cho phép người dùng điều chỉnh các siêu tham số:
    - Kích thước bầy đàn (N_pop)
    - Số vòng lặp tối đa (T)
    - Hằng số xoắn ốc (b)
    - Hệ số điều khiển a_max, a_min (yêu cầu a_max > a_min >= 0.0)
    - Seed ngẫu nhiên (tùy chọn)
    """

    params_changed = pyqtSignal() if _HAS_PYQT6 else None

    def __init__(self, parent: Optional[Any] = None) -> None:
        if not _HAS_PYQT6:
            raise ImportError(
                "Thư viện PyQt6 chưa được cài đặt trong môi trường hiện tại. "
                "Vui lòng chạy: pip install PyQt6"
            )
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)

        group_box = QGroupBox("Tham số Thuật toán Bầy Cá voi (WOA)")
        form_layout = QFormLayout(group_box)
        form_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        # 1. Kích thước bầy đàn (Population Size)
        self.spin_pop_size = QSpinBox()
        self.spin_pop_size.setRange(10, 500)
        self.spin_pop_size.setValue(POPULATION_SIZE)
        self.spin_pop_size.setToolTip("Số lượng cá thể cá voi trong bầy đàn mỗi vòng lặp (Mặc định: 50).")
        form_layout.addRow(QLabel("Kích thước bầy đàn (N):"), self.spin_pop_size)

        # 2. Số vòng lặp tối đa (Max Generations / Iterations)
        self.spin_max_gen = QSpinBox()
        self.spin_max_gen.setRange(1, 2000)
        self.spin_max_gen.setValue(MAX_GENERATIONS)
        self.spin_max_gen.setToolTip("Số vòng lặp tìm kiếm sau bước khởi tạo ban đầu (Mặc định: 199).")
        form_layout.addRow(QLabel("Số vòng lặp (Iterations):"), self.spin_max_gen)

        # 3. Hằng số xoắn ốc (b)
        self.spin_b = QDoubleSpinBox()
        self.spin_b.setRange(0.1, 10.0)
        self.spin_b.setSingleStep(0.1)
        self.spin_b.setDecimals(2)
        self.spin_b.setValue(WOA_B)
        self.spin_b.setToolTip("Hằng số định hình quỹ đạo xoắn ốc logarit khi tấn công con mồi (Mặc định: 1.0).")
        form_layout.addRow(QLabel("Hằng số xoắn ốc (b):"), self.spin_b)

        # 4. Hệ số a ban đầu (a_max)
        self.spin_a_max = QDoubleSpinBox()
        self.spin_a_max.setRange(0.1, 5.0)
        self.spin_a_max.setSingleStep(0.1)
        self.spin_a_max.setDecimals(2)
        self.spin_a_max.setValue(WOA_A_MAX)
        self.spin_a_max.setToolTip("Giá trị ban đầu của hệ số điều khiển a giúp mở rộng khám phá (Mặc định: 2.0).")
        form_layout.addRow(QLabel("Hệ số a ban đầu (a_max):"), self.spin_a_max)

        # 5. Hệ số a kết thúc (a_min)
        self.spin_a_min = QDoubleSpinBox()
        self.spin_a_min.setRange(0.0, 2.0)
        self.spin_a_min.setSingleStep(0.1)
        self.spin_a_min.setDecimals(2)
        self.spin_a_min.setValue(WOA_A_MIN)
        self.spin_a_min.setToolTip("Giá trị kết thúc của hệ số điều khiển a để hội tụ khai thác (Mặc định: 0.0; phải nhỏ hơn a_max).")
        form_layout.addRow(QLabel("Hệ số a kết thúc (a_min):"), self.spin_a_min)

        # Nhãn cảnh báo validation khi a_min >= a_max
        self.lbl_warning = QLabel("")
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setStyleSheet("color: #D32F2F; font-weight: bold;")
        self.lbl_warning.setVisible(False)
        form_layout.addRow(self.lbl_warning)

        # 6. Tùy chọn Seed cố định
        seed_layout = QHBoxLayout()
        self.check_seed = QCheckBox("Cố định Seed")
        self.check_seed.setChecked(False)
        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(1, 999999)
        self.spin_seed.setValue(42)
        self.spin_seed.setEnabled(False)
        self.check_seed.toggled.connect(self.spin_seed.setEnabled)
        seed_layout.addWidget(self.check_seed)
        seed_layout.addWidget(self.spin_seed)
        form_layout.addRow(QLabel("Seed ngẫu nhiên:"), seed_layout)

        # 7. Chế độ Benchmark chuẩn (Khóa tham số) vs Khảo sát (Tự do chỉnh sửa)
        self.check_benchmark_mode = QCheckBox("Khóa chế độ Benchmark chuẩn (Config cố định)")
        self.check_benchmark_mode.setChecked(False)
        self.check_benchmark_mode.setToolTip("Khi bật, khóa các tham số theo đúng quy chuẩn 180 runs của đồ án.")
        self.check_benchmark_mode.toggled.connect(self.set_benchmark_mode)
        form_layout.addRow(QLabel("Chế độ chạy:"), self.check_benchmark_mode)

        # Nút khôi phục mặc định
        btn_layout = QHBoxLayout()
        self.btn_reset = QPushButton("Khôi phục mặc định")
        self.btn_reset.clicked.connect(self.reset_to_defaults)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_reset)
        form_layout.addRow(btn_layout)

        main_layout.addWidget(group_box)

        # Kết nối sự kiện thay đổi tham số
        self.spin_pop_size.valueChanged.connect(self._on_param_changed)
        self.spin_max_gen.valueChanged.connect(self._on_param_changed)
        self.spin_b.valueChanged.connect(self._on_param_changed)
        self.spin_a_max.valueChanged.connect(self._on_param_changed)
        self.spin_a_min.valueChanged.connect(self._on_param_changed)
        self.check_seed.toggled.connect(self._on_param_changed)
        self.spin_seed.valueChanged.connect(self._on_param_changed)

        self._validate_a_bounds()

    def _validate_a_bounds(self) -> bool:
        """Kiểm tra điều kiện a_max > a_min >= 0.0 và cập nhật cảnh báo trên UI."""
        a_max = self.spin_a_max.value()
        a_min = self.spin_a_min.value()
        if not (a_max > a_min >= 0.0):
            self.lbl_warning.setText(
                f"Cảnh báo: Tham số không hợp lệ (a_min = {a_min:.2f} >= a_max = {a_max:.2f}). "
                "Vui lòng điều chỉnh để a_min < a_max."
            )
            self.lbl_warning.setVisible(True)
            self.spin_a_min.setStyleSheet("border: 1px solid #D32F2F;")
            self.spin_a_max.setStyleSheet("border: 1px solid #D32F2F;")
            return False

        self.lbl_warning.clear()
        self.lbl_warning.setVisible(False)
        self.spin_a_min.setStyleSheet("")
        self.spin_a_max.setStyleSheet("")
        return True

    def is_valid(self) -> bool:
        """Trả về True nếu toàn bộ tham số trên widget hợp lệ."""
        return self._validate_a_bounds()

    def _on_param_changed(self) -> None:
        self._validate_a_bounds()
        if self.params_changed is not None:
            self.params_changed.emit()

    def get_params(self) -> Dict[str, Any]:
        """
        Lấy toàn bộ tham số người dùng đã cấu hình trên giao diện.

        Returns:
            Dict[str, Any]: Dictionary tham số chuẩn truyền vào run_woa().
        """
        if not self._validate_a_bounds():
            raise ValueError(
                f"Tham số WOA không hợp lệ: yêu cầu a_max > a_min >= 0.0 "
                f"(nhận a_max={self.spin_a_max.value():.2f}, a_min={self.spin_a_min.value():.2f})."
            )

        seed_val = self.spin_seed.value() if self.check_seed.isChecked() else None
        pop_size = self.spin_pop_size.value()
        max_gen = self.spin_max_gen.value()
        return {
            "population_size": pop_size,
            "max_generations": max_gen,
            "max_evaluations": pop_size * (1 + max_gen),
            "b": self.spin_b.value(),
            "a_max": self.spin_a_max.value(),
            "a_min": self.spin_a_min.value(),
            "seed": seed_val,
        }

    def set_params(self, params: Dict[str, Any]) -> None:
        """Nạp các tham số từ bên ngoài vào giao diện."""
        if "population_size" in params or "pop_size" in params:
            self.spin_pop_size.setValue(int(params.get("population_size", params.get("pop_size"))))
        if "max_generations" in params:
            self.spin_max_gen.setValue(int(params["max_generations"]))
        if "b" in params:
            self.spin_b.setValue(float(params["b"]))
        if "a_max" in params:
            self.spin_a_max.setValue(float(params["a_max"]))
        if "a_min" in params:
            self.spin_a_min.setValue(float(params["a_min"]))
        if "seed" in params:
            seed_val = params["seed"]
            if seed_val is not None:
                self.check_seed.setChecked(True)
                self.spin_seed.setValue(int(seed_val))
            else:
                self.check_seed.setChecked(False)
        self._validate_a_bounds()

    def set_benchmark_mode(self, enabled: bool) -> None:
        """
        Bật/tắt chế độ Benchmark chuẩn.
        Khi bật (True), khôi phục cấu hình chuẩn và khóa các ô nhập liệu.
        """
        if enabled:
            self.reset_to_defaults()
        editable = not enabled
        self.spin_pop_size.setEnabled(editable)
        self.spin_max_gen.setEnabled(editable)
        self.spin_b.setEnabled(editable)
        self.spin_a_max.setEnabled(editable)
        self.spin_a_min.setEnabled(editable)
        self.check_seed.setEnabled(editable)
        self.spin_seed.setEnabled(editable and self.check_seed.isChecked())
        self.btn_reset.setEnabled(editable)

    def reset_to_defaults(self) -> None:
        """Khôi phục lại toàn bộ tham số chuẩn đồ án từ config.py."""
        self.spin_pop_size.setValue(POPULATION_SIZE)
        self.spin_max_gen.setValue(MAX_GENERATIONS)
        self.spin_b.setValue(WOA_B)
        self.spin_a_max.setValue(WOA_A_MAX)
        self.spin_a_min.setValue(WOA_A_MIN)
        self.check_seed.setChecked(False)
        self._validate_a_bounds()
