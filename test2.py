import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import mss
import mss.tools
import sounddevice as sd
import soundfile as sf

from PySide6.QtCore import QObject, QPoint, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


SAVE_ROOT = Path.home() / "OverlayCaptures"
AUDIO_DIR = SAVE_ROOT / "audio"
SCREENSHOT_DIR = SAVE_ROOT / "screenshots"


def timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")


class HotkeySignals(QObject):
    toggle_recording = Signal()
    take_screenshot = Signal()
    show_overlay = Signal()


class AudioRecorder(QThread):
    """Capture audio and write it to disk outside the UI thread."""

    recording_started = Signal(str)
    recording_saved = Signal(str)
    failed = Signal(str)
    warning = Signal(str)

    def __init__(self, device=None, parent=None):
        super().__init__(parent)
        self.device = device
        self.stop_event = threading.Event()

    def request_stop(self):
        self.stop_event.set()

    def run(self):
        blocks = queue.Queue(maxsize=256)
        audio_warning = threading.Event()

        def callback(indata, frames, timing, status):
            if status:
                audio_warning.set()

            try:
                blocks.put_nowait(bytes(indata))
            except queue.Full:
                # Never block the real-time audio callback.
                audio_warning.set()

        try:
            AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            path = AUDIO_DIR / f"recording_{timestamp()}.wav"

            info = sd.query_devices(self.device, "input")
            sample_rate = int(info["default_samplerate"])

            sd.check_input_settings(
                device=self.device,
                channels=1,
                dtype="int16",
                samplerate=sample_rate,
            )

            with sf.SoundFile(
                str(path),
                mode="w",
                samplerate=sample_rate,
                channels=1,
                subtype="PCM_16",
                format="WAV",
            ) as audio_file:
                with sd.RawInputStream(
                    device=self.device,
                    samplerate=sample_rate,
                    channels=1,
                    dtype="int16",
                    blocksize=2048,
                    callback=callback,
                ):
                    self.recording_started.emit(str(path))

                    while not self.stop_event.is_set():
                        try:
                            data = blocks.get(timeout=0.1)
                        except queue.Empty:
                            continue

                        audio_file.buffer_write(data, dtype="int16")

                # Stream is closed, so no more callbacks can add data.
                while True:
                    try:
                        data = blocks.get_nowait()
                    except queue.Empty:
                        break

                    audio_file.buffer_write(data, dtype="int16")

            if audio_warning.is_set():
                self.warning.emit(
                    "Audio buffering reported a problem. "
                    "The recording may contain gaps."
                )

            self.recording_saved.emit(str(path))

        except Exception as exc:
            self.failed.emit(f"Microphone recording failed: {exc}")


class ScreenshotWorker(QThread):
    """Save a screenshot without previewing or interpreting it."""

    failed = Signal(str)

    def run(self):
        try:
            SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
            path = SCREENSHOT_DIR / f"screenshot_{timestamp()}.png"

            # Create MSS inside the worker that uses it.
            with mss.mss() as capture:
                # Monitor 0 is the combined desktop across all monitors.
                image = capture.grab(capture.monitors[0])
                mss.tools.to_png(
                    image.rgb,
                    image.size,
                    output=str(path),
                )

            # Intentionally no success popup, sound, or output message.

        except Exception as exc:
            self.failed.emit(f"Screenshot failed: {exc}")


class DragHeader(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.drag_offset = None
        self.setCursor(Qt.CursorShape.SizeAllCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_offset = (
                event.globalPosition().toPoint()
                - self.window().frameGeometry().topLeft()
            )
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if (
            self.drag_offset is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            self.window().move(
                event.globalPosition().toPoint() - self.drag_offset
            )
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_offset = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)


class OverlayUI(QWidget):
    def __init__(self):
        super().__init__()

        self.recorder = None
        self.screenshot_worker = None
        self.hotkey_listener = None
        self.recording_since = None
        self.closing = False

        self.setWindowTitle("Transparent Overlay Assistant")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAutoFillBackground(False)

        self.resize(560, 460)
        self.setMinimumSize(470, 400)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(8, 8, 8, 8)

        card = QFrame(self)
        card.setObjectName("card")
        outer_layout.addWidget(card)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 18)
        layout.setSpacing(10)

        header = DragHeader(card)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)

        title = QLabel("✦ Overlay Assistant")
        title.setObjectName("title")
        title.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

        hide_button = QPushButton("−")
        hide_button.setObjectName("hideButton")
        hide_button.setFixedSize(30, 30)
        hide_button.setToolTip("Hide overlay (Esc). Restore: Ctrl+Alt+D")
        hide_button.clicked.connect(self.hide_overlay)

        close_button = QPushButton("✕")
        close_button.setObjectName("closeButton")
        close_button.setFixedSize(30, 30)
        close_button.setToolTip("Exit application")
        close_button.clicked.connect(self.close)

        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(hide_button)
        header_layout.addWidget(close_button)
        layout.addWidget(header)

        subtitle = QLabel(
            "Ctrl+Alt+R: record / stop  •  Ctrl+Alt+S: screenshot\n"
            "Esc: hide  •  Ctrl+Alt+D: show overlay"
        )
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        device_row = QHBoxLayout()
        device_row.addWidget(QLabel("Audio input:"))

        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(150)
        device_row.addWidget(self.device_combo, 1)
        layout.addLayout(device_row)

        self.recording_status = QLabel("● Microphone idle")
        layout.addWidget(self.recording_status)

        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setAutoFillBackground(False)
        self.output.viewport().setAutoFillBackground(False)
        self.output.setPlainText(
            "AI is not connected. Audio is saved without transcription.\n"
            "Screenshots are saved silently, without interpretation.\n\n"
            "Press Esc to hide this overlay.\n"
            "Press Ctrl+Alt+D to bring it back.\n"
            "Hiding does not stop an active recording.\n\n"
            f"Save folder: {SAVE_ROOT}"
        )
        layout.addWidget(self.output, 1)

        action_row = QHBoxLayout()

        self.record_button = QPushButton("Start recording")
        self.record_button.clicked.connect(self.toggle_recording)

        screenshot_button = QPushButton("Screenshot")
        screenshot_button.clicked.connect(self.take_screenshot)

        action_row.addWidget(self.record_button)
        action_row.addWidget(screenshot_button)
        layout.addLayout(action_row)

        input_row = QHBoxLayout()

        self.input = QLineEdit()
        self.input.setPlaceholderText("Ask something…")
        self.input.setClearButtonEnabled(True)
        self.input.returnPressed.connect(self.submit_message)

        send_button = QPushButton("Send")
        send_button.clicked.connect(self.submit_message)

        input_row.addWidget(self.input, 1)
        input_row.addWidget(send_button)
        layout.addLayout(input_row)

        self.setStyleSheet("""
            QWidget {
                color: #ffffff;
                font-family: "Segoe UI", sans-serif;
                font-size: 14px;
                background-color: transparent;
            }

            QFrame#card {
                background-color: rgba(20, 24, 35, 51);
                border: 1px solid rgba(255, 255, 255, 90);
                border-radius: 16px;
            }

            QLabel#title {
                font-size: 17px;
                font-weight: bold;
            }

            QLabel#subtitle {
                color: #e5e7eb;
                font-size: 12px;
            }

            QTextEdit {
                border: 1px solid rgba(255, 255, 255, 60);
                border-radius: 10px;
                padding: 10px;
                selection-background-color: #4f46e5;
            }

            QTextEdit QWidget {
                background-color: transparent;
            }

            QLineEdit, QComboBox {
                border: 1px solid rgba(255, 255, 255, 100);
                border-radius: 8px;
                padding: 8px;
                selection-background-color: #4f46e5;
            }

            QLineEdit:focus, QComboBox:focus {
                border: 1px solid #a5b4fc;
            }

            QComboBox QAbstractItemView {
                background-color: #202431;
                color: #ffffff;
                selection-background-color: #4f46e5;
            }

            QPushButton {
                border: 1px solid rgba(255, 255, 255, 90);
                border-radius: 8px;
                padding: 9px 12px;
            }

            QPushButton:hover {
                background-color: rgba(99, 102, 241, 70);
                border: 1px solid #a5b4fc;
            }

            QPushButton:pressed {
                background-color: rgba(79, 70, 229, 100);
            }

            QPushButton:disabled {
                color: #a1a1aa;
            }

            QPushButton#closeButton,
            QPushButton#hideButton {
                border: none;
                padding: 0;
            }

            QPushButton#closeButton:hover {
                background-color: rgba(220, 38, 38, 90);
            }

            QPushButton#hideButton:hover {
                background-color: rgba(99, 102, 241, 90);
            }

            QScrollBar:vertical {
                width: 8px;
                background-color: transparent;
            }

            QScrollBar::handle:vertical {
                background-color: rgba(255, 255, 255, 110);
                border-radius: 4px;
                min-height: 20px;
            }

            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0;
            }

            QScrollBar::add-page:vertical,
            QScrollBar::sub-page:vertical {
                background-color: transparent;
            }
        """)

        for button in self.findChildren(QPushButton):
            button.setCursor(Qt.CursorShape.PointingHandCursor)

        # Esc hides the overlay instead of closing the application.
        self.escape_shortcut = QShortcut(QKeySequence("Esc"), self)
        self.escape_shortcut.activated.connect(self.hide_overlay)

        self.recording_timer = QTimer(self)
        self.recording_timer.setInterval(1000)
        self.recording_timer.timeout.connect(
            self.update_recording_status
        )

        # Pynput callbacks run on another thread.
        # Queued signals safely hand actions back to Qt's UI thread.
        self.hotkey_signals = HotkeySignals(self)

        self.hotkey_signals.toggle_recording.connect(
            self.toggle_recording,
            Qt.ConnectionType.QueuedConnection,
        )
        self.hotkey_signals.take_screenshot.connect(
            self.take_screenshot,
            Qt.ConnectionType.QueuedConnection,
        )
        self.hotkey_signals.show_overlay.connect(
            self.show_overlay,
            Qt.ConnectionType.QueuedConnection,
        )

        self.load_audio_devices()
        self.start_global_hotkeys()

    def log(self, message):
        # Insert plain text rather than treating messages as HTML.
        cursor = self.output.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(f"\n\n{message}")
        self.output.setTextCursor(cursor)
        self.output.ensureCursorVisible()

    def load_audio_devices(self):
        self.device_combo.addItem("System default microphone", None)

        try:
            for index, device in enumerate(sd.query_devices()):
                if device["max_input_channels"] > 0:
                    self.device_combo.addItem(
                        f"{index}: {device['name']}",
                        index,
                    )
        except Exception as exc:
            self.log(f"Could not list audio devices: {exc}")

    def start_global_hotkeys(self):
        try:
            from pynput import keyboard

            self.hotkey_listener = keyboard.GlobalHotKeys({
                "<ctrl>+<alt>+r": (
                    self.hotkey_signals.toggle_recording.emit
                ),
                "<ctrl>+<alt>+s": (
                    self.hotkey_signals.take_screenshot.emit
                ),
                "<ctrl>+<alt>+d": (
                    self.hotkey_signals.show_overlay.emit
                ),
            })
            self.hotkey_listener.start()

        except Exception as exc:
            self.hotkey_listener = None
            self.log(
                f"Global shortcuts unavailable: {exc}\n"
                "Use the recording and screenshot buttons instead.\n"
                "Avoid hiding the overlay: Ctrl+Alt+D is unavailable."
            )

    def hide_overlay(self):
        """Hide the window but keep the app and hotkeys running."""
        if self.closing:
            return

        # Avoid hiding the only window if the hotkey listener has stopped
        # or could not start.
        if (
            self.hotkey_listener is None
            or not self.hotkey_listener.is_alive()
        ):
            self.log(
                "Cannot hide: the global shortcut listener is not running.\n"
                "Ctrl+Alt+D would not be able to restore the overlay."
            )
            return

        self.hide()

    def show_overlay(self):
        """Restore the overlay when Ctrl+Alt+D is pressed."""
        if self.closing:
            return

        self.showNormal()

        # Recenter only if the window is completely off-screen,
        # for example after disconnecting a monitor.
        visible_on_screen = any(
            screen.availableGeometry().intersects(self.frameGeometry())
            for screen in QApplication.screens()
        )
        if not visible_on_screen:
            self.position_on_screen()

        self.raise_()
        self.activateWindow()
        self.input.setFocus()

    def toggle_recording(self):
        if self.closing:
            return

        if self.recorder is not None:
            self.record_button.setEnabled(False)
            self.record_button.setText("Saving…")
            self.recording_timer.stop()
            self.recording_status.setText("● Stopping and saving…")
            self.recorder.request_stop()
            return

        self.device_combo.setEnabled(False)
        self.record_button.setEnabled(False)
        self.record_button.setText("Starting…")
        self.recording_status.setText("● Opening microphone…")

        worker = AudioRecorder(
            device=self.device_combo.currentData(),
            parent=self,
        )
        self.recorder = worker

        worker.recording_started.connect(self.on_recording_started)
        worker.recording_saved.connect(self.on_recording_saved)
        worker.failed.connect(self.log)
        worker.warning.connect(self.log)
        worker.finished.connect(self.on_recording_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def on_recording_started(self, path):
        if self.closing:
            return

        # A second shortcut press may already have requested a stop.
        if self.recorder is None or self.recorder.stop_event.is_set():
            return

        self.recording_since = time.monotonic()
        self.record_button.setText("Stop recording")
        self.record_button.setEnabled(True)
        self.recording_status.setStyleSheet("color: #fca5a5;")
        self.update_recording_status()
        self.recording_timer.start()

    def update_recording_status(self):
        if self.recording_since is None:
            return

        elapsed = int(time.monotonic() - self.recording_since)
        minutes, seconds = divmod(elapsed, 60)
        self.recording_status.setText(
            f"● RECORDING  {minutes:02d}:{seconds:02d}"
        )

    def on_recording_saved(self, path):
        self.log(f"Audio saved:\n{path}")

    def on_recording_finished(self):
        self.recording_timer.stop()
        self.recording_since = None
        self.recorder = None

        self.record_button.setText("Start recording")
        self.record_button.setEnabled(True)
        self.device_combo.setEnabled(True)

        self.recording_status.setText("● Microphone idle")
        self.recording_status.setStyleSheet("color: #ffffff;")

    def take_screenshot(self):
        if self.closing or self.screenshot_worker is not None:
            return

        worker = ScreenshotWorker(self)
        self.screenshot_worker = worker
        worker.failed.connect(self.log)
        worker.finished.connect(self.on_screenshot_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def on_screenshot_finished(self):
        self.screenshot_worker = None

    def submit_message(self):
        text = self.input.text().strip()
        if not text:
            return

        self.log(
            f"You: {text}\n"
            "UI: Input received. AI is not connected yet."
        )
        self.input.clear()
        self.input.setFocus()

    def position_on_screen(self):
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.move(
                available.center()
                - QPoint(self.width() // 2, self.height() // 2)
            )

    def closeEvent(self, event):
        """The X button exits; Esc never calls this method."""
        self.closing = True
        self.recording_timer.stop()

        if self.hotkey_listener is not None:
            self.hotkey_listener.stop()

        # Finish writing the WAV before destroying its worker.
        if self.recorder is not None:
            self.recorder.request_stop()
            self.recorder.wait()

        if self.screenshot_worker is not None:
            self.screenshot_worker.wait()

        event.accept()

        # Explicitly quit because automatic last-window quitting is disabled.
        app = QApplication.instance()
        if app is not None:
            app.quit()


if __name__ == "__main__":
    app = QApplication(sys.argv)

    # Keep the event loop running while the overlay is hidden.
    # The X button explicitly quits through closeEvent().
    app.setQuitOnLastWindowClosed(False)

    overlay = OverlayUI()
    overlay.show()
    overlay.position_on_screen()
    overlay.input.setFocus()

    sys.exit(app.exec())
