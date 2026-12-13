"""구글 드라이브 저장/가져오기 화면: 복사 진행 창과 드라이브 모델 목록."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QEventLoop, QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressDialog,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core import drive_sync as ds
from ..core.downloader import human_eta
from ..core.hardware import format_bytes
from ..core.settings import Settings
from .workers import run_in_background


class _Bridge(QObject):
    progress = Signal(object, object, str)


def run_copy(parent: Optional[QWidget], title: str, fn: Callable[[Callable, Callable], Any]):
    """fn(progress, cancelled)을 백그라운드에서 돌리며 진행 창을 띄운다.
    돌려주는 값: ('ok', 결과) | ('cancel', None) | ('error', 예외)."""
    dlg = QProgressDialog(title, "취소", 0, 1000, parent)
    dlg.setWindowTitle(title)
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumDuration(0)
    dlg.setMinimumWidth(460)
    dlg.setAutoClose(False)
    dlg.setAutoReset(False)
    bridge = _Bridge()
    state = {"cancel": False, "result": None, "t0": time.monotonic(), "last": 0.0}
    loop = QEventLoop()

    def on_progress(done, total, name):
        if dlg.wasCanceled():
            return
        el = max(time.monotonic() - state["t0"], 0.001)
        speed = done / el
        eta = (total - done) / speed if speed > 0 else None
        dlg.setValue(int(1000 * done / total) if total else 0)
        dlg.setLabelText(f"{title}\n\n{name}\n{format_bytes(done)} / {format_bytes(total)}"
                         f" · {format_bytes(int(speed))}/s · 남은 시간 {human_eta(eta)}")

    def progress(done, total, name):     # 작업 스레드에서 불림: 너무 자주 보내지 않는다
        now = time.monotonic()
        if now - state["last"] >= 0.15 or done >= total:
            state["last"] = now
            bridge.progress.emit(done, total, name)

    def finish(kind, value):
        state["result"] = (kind, value)
        loop.quit()

    bridge.progress.connect(on_progress)
    dlg.canceled.connect(lambda: state.update(cancel=True))
    run_in_background(lambda: fn(progress, lambda: state["cancel"]),
                      lambda r: finish("ok", r),
                      lambda e: finish("cancel" if isinstance(e, ds.Cancelled) else "error", e))
    dlg.show()
    loop.exec()
    dlg.close()
    dlg.deleteLater()
    return state["result"]


def ask_folder(parent: QWidget, settings: Settings, save: Callable[[], None]) -> Optional[Path]:
    start = settings.drive_folder or str(ds.find_drive_roots()[0] if ds.find_drive_roots() else Path.home())
    d = QFileDialog.getExistingDirectory(parent, "모델을 저장할 구글 드라이브 폴더 선택", start)
    if not d:
        return None
    settings.drive_folder = d
    save()
    return Path(d)


def no_drive_message(parent: QWidget, settings: Settings, save: Callable[[], None]) -> Optional[Path]:
    """드라이브 앱 폴더를 못 찾았을 때: 설치 안내 + 폴더 직접 고르기."""
    box = QMessageBox(parent)
    box.setWindowTitle("구글 드라이브 폴더를 찾지 못했어요")
    box.setIcon(QMessageBox.Information)
    box.setText("이 컴퓨터에서 구글 드라이브 데스크톱 앱의 폴더를 찾지 못했어요.\n\n"
                "구글 드라이브 데스크톱 앱을 설치하고 로그인하면 자동으로 찾아요. "
                "드라이브와 동기화되는 폴더를 직접 골라도 돼요.")
    pick = box.addButton("📁 폴더 직접 고르기…", QMessageBox.AcceptRole)
    get = box.addButton("⬇️ 드라이브 앱 받기", QMessageBox.ActionRole)
    box.addButton("닫기", QMessageBox.RejectRole)
    box.exec()
    if box.clickedButton() is get:
        QDesktopServices.openUrl(QUrl(ds.DRIVE_DOWNLOAD_URL))
    elif box.clickedButton() is pick:
        return ask_folder(parent, settings, save)
    return None


def drive_folder(parent: QWidget, settings: Settings, save: Callable[[], None]) -> Optional[Path]:
    f = ds.resolve_folder(settings.drive_folder)
    return f if f else no_drive_message(parent, settings, save)


COLS = ["이름", "양자화", "크기", "저장한 날짜", "상태"]


class DriveDialog(QDialog):
    """드라이브 폴더에 저장된 모델 목록과 [내 모델로 가져오기]."""
    imported = Signal(str)

    def __init__(self, settings: Settings, save_settings: Callable[[], None], parent=None):
        super().__init__(parent)
        self.settings = settings
        self.save_settings = save_settings
        self.models: list[ds.DriveModel] = []
        self._seq = 0
        self.setWindowTitle("☁️ 구글 드라이브의 모델")
        self.resize(820, 480)
        root = QVBoxLayout(self)

        top = QHBoxLayout()
        self.folder_lbl = QLabel()
        self.folder_lbl.setWordWrap(True)
        self.folder_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.change_btn = QPushButton("📁 폴더 바꾸기…")
        self.change_btn.clicked.connect(self._change)
        self.auto_btn = QPushButton("↺ 자동으로")
        self.auto_btn.setToolTip("구글 드라이브 앱 폴더 안의 'LlamaLauncher 모델' 폴더를 써요.")
        self.auto_btn.clicked.connect(self._auto)
        self.open_btn = QPushButton("📂 폴더 열기")
        self.open_btn.clicked.connect(self._open)
        top.addWidget(self.folder_lbl, 1)
        for b in (self.change_btn, self.auto_btn, self.open_btn):
            top.addWidget(b)
        root.addLayout(top)

        self.hint = QLabel()
        self.hint.setObjectName("hint")
        self.hint.setWordWrap(True)
        self.hint.setOpenExternalLinks(True)
        root.addWidget(self.hint)

        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, len(COLS)):
            h.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.doubleClicked.connect(lambda *_: self._import())
        root.addWidget(self.table, 1)

        self.empty_lbl = QLabel()
        self.empty_lbl.setObjectName("hint")
        self.empty_lbl.setAlignment(Qt.AlignCenter)
        self.empty_lbl.setWordWrap(True)
        root.addWidget(self.empty_lbl, 1)

        bar = QHBoxLayout()
        self.import_btn = QPushButton("⬇️ 내 모델로 가져오기")
        self.import_btn.setObjectName("primary")
        self.import_btn.setToolTip("이 컴퓨터의 모델 폴더로 복사해요. 드라이브의 파일은 그대로 둬요.")
        self.import_btn.clicked.connect(self._import)
        self.refresh_btn = QPushButton("🔄 새로고침")
        self.refresh_btn.clicked.connect(self.refresh)
        close = QPushButton("닫기")
        close.clicked.connect(self.accept)
        bar.addWidget(self.import_btn)
        bar.addStretch(1)
        bar.addWidget(self.refresh_btn)
        bar.addWidget(close)
        root.addLayout(bar)
        self.refresh()

    # ------------------------------------------------------------------
    def folder(self) -> Optional[Path]:
        return ds.resolve_folder(self.settings.drive_folder)

    def refresh(self) -> None:
        f = self.folder()
        auto = not self.settings.drive_folder
        self.auto_btn.setVisible(not auto and bool(ds.find_drive_roots()))
        self.open_btn.setEnabled(bool(f and f.is_dir()))
        self.change_btn.setText("📁 폴더 바꾸기…" if f else "📁 폴더 고르기…")
        if f is None:
            self.folder_lbl.setText("<b>저장 폴더:</b> 찾지 못했어요")
            self.hint.setText("구글 드라이브 데스크톱 앱을 설치하고 로그인하면 자동으로 찾아요. "
                              f"<a href='{ds.DRIVE_DOWNLOAD_URL}'>드라이브 앱 받기</a> · "
                              "또는 [📁 폴더 고르기…]로 드라이브와 동기화되는 폴더를 직접 고르세요.")
            self._fill([])
            return
        self.folder_lbl.setText(f"<b>저장 폴더:</b> {f}" + (" <i>(자동)</i>" if auto else ""))
        self.hint.setText("다른 컴퓨터에서 저장한 모델은 드라이브 앱이 이 컴퓨터로 동기화한 뒤에 보여요. "
                          "가져오면 드라이브 앱이 파일을 받으면서 복사하므로, 처음에는 시간이 걸릴 수 있어요.")
        self._seq += 1
        seq = self._seq
        self.refresh_btn.setEnabled(False)
        self.empty_lbl.setText("드라이브 폴더를 살펴보는 중…")
        self.empty_lbl.show()

        def done(models):
            if seq != self._seq:
                return
            self.refresh_btn.setEnabled(True)
            self._fill(models)

        def failed(e):
            if seq == self._seq:
                self.refresh_btn.setEnabled(True)
                self._fill([])
                self.empty_lbl.setText(f"드라이브 폴더를 읽지 못했어요: {e}")

        run_in_background(lambda: ds.list_models(f), done, failed)

    def _fill(self, models: list[ds.DriveModel]) -> None:
        self.models = models
        mdir = Path(self.settings.models_dir)
        self.table.setRowCount(len(models))
        for r, dm in enumerate(models):
            status = []
            if ds.local_copy(dm, mdir):
                status.append("✅ 내 모델에 있음")
            if dm.missing():
                status.append(f"⏳ 파일 {len(dm.missing())}개 동기화 대기")
            if dm.meta_path is None:
                status.append("직접 넣은 파일")
            cells = [dm.display_name + (f"  ·  {dm.repo}" if dm.repo else ""), dm.quant, format_bytes(dm.size),
                     dm.saved_at.strftime("%Y-%m-%d %H:%M") if dm.saved_at else "", " · ".join(status)]
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if c == 0:
                    it.setToolTip(str(dm.main_path))
                self.table.setItem(r, c, it)
        self.table.setVisible(bool(models))
        self.empty_lbl.setVisible(not models)
        if not models:
            self.empty_lbl.setText("드라이브 폴더에 저장된 모델이 아직 없어요.\n"
                                   "[내 모델] 탭에서 모델을 고르고 [☁️ 구글 드라이브에 저장]을 눌러 보세요.")
        self._update_buttons()

    def current(self) -> Optional[ds.DriveModel]:
        rows = {i.row() for i in self.table.selectedIndexes()}
        return self.models[min(rows)] if rows and min(rows) < len(self.models) else None

    def _update_buttons(self) -> None:
        self.import_btn.setEnabled(self.current() is not None)

    def _change(self) -> None:
        if ask_folder(self, self.settings, self.save_settings):
            self.refresh()

    def _auto(self) -> None:
        self.settings.drive_folder = ""
        self.save_settings()
        self.refresh()

    def _open(self) -> None:
        f = self.folder()
        if f and f.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(f)))

    def _import(self) -> None:
        dm = self.current()
        if not dm:
            return
        mdir = Path(self.settings.models_dir)
        have = ds.local_copy(dm, mdir)
        if have and QMessageBox.question(
                self, "이미 있는 모델", f"'{dm.display_name}'은(는) 이미 내 모델에 있어요.\n"
                "그래도 내용을 확인하고 다른 파일만 다시 복사할까요?") != QMessageBox.Yes:
            return
        if not have and QMessageBox.question(
                self, "내 모델로 가져오기",
                f"'{dm.display_name}' ({format_bytes(dm.size)})을(를) 이 컴퓨터로 복사할까요?\n\n"
                f"복사할 곳: {ds.import_dest(dm, mdir)}\n드라이브의 파일은 그대로 둬요.") != QMessageBox.Yes:
            return
        kind, value = run_copy(self, f"'{dm.display_name}' 가져오는 중",
                               lambda p, c: ds.import_model(dm, mdir, p, c))
        if kind == "ok":
            self.imported.emit(str(value))
            QMessageBox.information(self, "가져왔어요",
                                    f"'{dm.display_name}'을(를) 내 모델로 가져왔어요."
                                    + (" 저장할 때와 내용이 같은지(SHA-256)도 확인했어요."
                                       if dm.files and all(f.sha256 for f in dm.files) else "")
                                    + "\n[내 모델] 탭에서 바로 실행할 수 있어요.")
        elif kind == "error":
            QMessageBox.warning(self, "가져오지 못했어요", str(value))
        self.refresh()
