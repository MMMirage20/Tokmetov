"""
Лабораторная работа 11 + дополнительные задания 3–6 (УМКД).
СППР: улучшение качества изображения для анализа пористого материала.
"""

import os
import sys
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from PyQt5.QtCore import QMetaObject, QObject, Qt, QStandardPaths, QThread, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

# Нативный QFileDialog на Windows часто «виснет» в «Загрузках» (OneDrive, оболочка).
_FILE_DIALOG_OPTIONS = QFileDialog.DontUseNativeDialog
if hasattr(QFileDialog, "DontUseCustomDirectoryIcons"):
    _FILE_DIALOG_OPTIONS |= QFileDialog.DontUseCustomDirectoryIcons


def _documents_dir() -> str:
    path = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
    return path if path else ""


def _normalize_save_path(
    path: str, selected_filter: str
) -> Tuple[str, Optional[str]]:
    """Путь для Pillow и формат save(format=...). None у формата — определит по расширению."""
    path = os.path.normpath(path.strip())
    root, ext = os.path.splitext(path)
    el = ext.lower()
    sel_up = (selected_filter or "").upper()

    known = {
        ".png": "PNG",
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".bmp": "BMP",
        ".tif": "TIFF",
        ".tiff": "TIFF",
    }
    if el in known:
        return path, known[el]
    if el in ("", "."):
        if sel_up.startswith("JPEG") or "(*.JPG" in sel_up:
            base = root if root else path
            return f"{base}.jpg", "JPEG"
        base = root if root else path
        return f"{base}.png", "PNG"
    return path, None


class _SaveWorker(QObject):
    """Рабочий объект в фоновом потоке: надёжнее, чем сигналы у подкласса QThread."""

    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(
        self, image: Image.Image, path: str, pil_format: Optional[str]
    ) -> None:
        super().__init__()
        self._image = image
        self._path = path
        self._pil_format = pil_format

    @pyqtSlot()
    def run_save(self) -> None:
        try:
            if self._pil_format:
                kw = {"format": self._pil_format}
                if self._pil_format == "JPEG":
                    kw["quality"] = 95
                    kw["optimize"] = True
                self._image.save(self._path, **kw)
            else:
                self._image.save(self._path)
        except Exception as e:
            self.failed.emit(str(e))
        else:
            self.finished_ok.emit(self._path)
        finally:
            self.finished.emit()


class PorosityImageEnhancer(QMainWindow):
    """Окно предобработки изображения: яркость, контраст, резкость, бинаризация, сброс, сохранение."""

    BASE_SLIDER = 10  # нейтральный множитель при делении на 10

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("СППР — улучшение качества изображения (лаб. 11)")
        self.resize(1000, 700)

        self._original: Optional[Image.Image] = None
        self._save_thread: Optional[QThread] = None
        self._save_worker: Optional[_SaveWorker] = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        self._preview = QLabel()
        self._preview.setAlignment(Qt.AlignCenter)
        self._preview.setMinimumSize(480, 360)
        self._preview.setStyleSheet("background: #2b2b2b; color: #aaa;")
        self._preview.setText("Откройте изображение")
        root.addWidget(self._preview, stretch=3)

        controls = QVBoxLayout()
        root.addLayout(controls, stretch=1)

        btn_open = QPushButton("Открыть изображение")
        btn_open.clicked.connect(self._open_image)
        controls.addWidget(btn_open)

        self.brightness_slider = self._make_slider(controls, "Яркость")
        self.contrast_slider = self._make_slider(controls, "Контрастность")
        self.sharpness_slider = self._make_slider(controls, "Резкость", sharpness=True)

        lbl_bin = QLabel("Порог бинаризации (0 — выкл.)")
        controls.addWidget(lbl_bin)
        self.binarization_slider = QSlider(Qt.Horizontal)
        self.binarization_slider.setRange(0, 255)
        self.binarization_slider.setValue(0)
        self.binarization_slider.setTickPosition(QSlider.TicksBothSides)
        self.binarization_slider.valueChanged.connect(self.set_transformed_frame)
        controls.addWidget(self.binarization_slider)

        self.median_check = QCheckBox("Применить сглаживание (Медианный фильтр)")
        self.median_check.stateChanged.connect(self.set_transformed_frame)
        controls.addWidget(self.median_check)

        btn_reset = QPushButton("Сбросить фильтры")
        btn_reset.clicked.connect(self._reset_filters)
        controls.addWidget(btn_reset)

        self.btn_save = QPushButton("Сохранить результат")
        self.btn_save.clicked.connect(self._save_result)
        controls.addWidget(self.btn_save)

        controls.addStretch()

    def _make_slider(
        self, layout: QVBoxLayout, title: str, *, sharpness: bool = False
    ) -> QSlider:
        layout.addWidget(QLabel(title))
        slider = QSlider(Qt.Horizontal)
        # Резкость: до 4.0 при /10 — эффект слабее яркости/контраста; шире диапазон.
        slider.setRange(0, 40 if sharpness else 20)
        slider.setValue(self.BASE_SLIDER)
        slider.setTickPosition(QSlider.TicksBothSides)
        slider.valueChanged.connect(self.set_transformed_frame)
        layout.addWidget(slider)
        return slider

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите изображение",
            _documents_dir(),
            "Изображения (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;Все файлы (*.*)",
            options=_FILE_DIALOG_OPTIONS,
        )
        if not path:
            return
        try:
            self._original = Image.open(path).convert("RGB")
        except OSError as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось открыть файл:\n{e}")
            return
        self.set_transformed_frame()

    def _reset_filters(self) -> None:
        self.contrast_slider.setValue(self.BASE_SLIDER)
        self.brightness_slider.setValue(self.BASE_SLIDER)
        self.sharpness_slider.setValue(self.BASE_SLIDER)
        self.set_transformed_frame()

    def _save_result(self) -> None:
        if self._original is None:
            QMessageBox.information(self, "Сохранение", "Сначала откройте изображение.")
            return
        if self._save_thread is not None and self._save_thread.isRunning():
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Сохранить результат",
            _documents_dir(),
            "PNG (*.png);;JPEG (*.jpg *.jpeg)",
            options=_FILE_DIALOG_OPTIONS,
        )
        if not path:
            return
        path, pil_fmt = _normalize_save_path(path, selected_filter)
        img = self._build_transformed_pil().copy()
        self.btn_save.setEnabled(False)

        thread = QThread(self)
        worker = _SaveWorker(img, path, pil_fmt)
        worker.moveToThread(thread)

        worker.finished_ok.connect(self._on_save_ok, Qt.QueuedConnection)
        worker.failed.connect(self._on_save_failed, Qt.QueuedConnection)
        # Нельзя вызывать run_save напрямую из started: exec() ещё не запущен,
        # и thread.quit() после сохранения не сработает. Ставим run_save в очередь потока.
        thread.started.connect(
            lambda: QMetaObject.invokeMethod(
                worker, "run_save", Qt.QueuedConnection
            )
        )
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._on_save_thread_finished, Qt.QueuedConnection)
        thread.finished.connect(thread.deleteLater)

        self._save_thread = thread
        self._save_worker = worker
        thread.start()

    def _on_save_thread_finished(self) -> None:
        self.btn_save.setEnabled(True)
        self._save_worker = None
        self._save_thread = None

    def _on_save_ok(self, path: str) -> None:
        QMessageBox.information(
            self,
            "Сохранение",
            f"Изображение успешно сохранено:\n{path}",
        )

    def _on_save_failed(self, message: str) -> None:
        QMessageBox.warning(
            self,
            "Ошибка",
            f"Не удалось сохранить:\n{message}",
        )

    def _build_transformed_pil(self) -> Image.Image:
        assert self._original is not None
        image = self._original.copy()

        if self.median_check.isChecked():
            image = image.filter(ImageFilter.MedianFilter(size=3))

        factor_b = self.brightness_slider.value() / 10.0
        factor_c = self.contrast_slider.value() / 10.0
        factor_s = self.sharpness_slider.value() / 10.0

        image = ImageEnhance.Brightness(image).enhance(factor_b)
        image = ImageEnhance.Contrast(image).enhance(factor_c)
        image = ImageEnhance.Sharpness(image).enhance(factor_s)

        thr = self.binarization_slider.value()
        if thr > 0:
            gray = image.convert("L")
            image = gray.point(lambda p, t=thr: 0 if p < t else 255)
            image = image.convert("RGB")

        return image

    def set_transformed_frame(self) -> None:
        if self._original is None:
            return
        image = self._build_transformed_pil()
        arr = np.ascontiguousarray(np.array(image))
        if arr.ndim != 3 or arr.shape[2] != 3:
            return
        h, w, _ = arr.shape
        bytes_per_line = 3 * w
        qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        # FastTransformation: без повторного сильного сглаживания при уменьшении,
        # иначе UnsharpMask/медиана на предпросмотре почти не видны.
        self._preview.setPixmap(
            pix.scaled(
                self._preview.size(),
                Qt.KeepAspectRatio,
                Qt.FastTransformation,
            )
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._original is not None:
            self.set_transformed_frame()


def main() -> None:
    app = QApplication(sys.argv)
    w = PorosityImageEnhancer()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
