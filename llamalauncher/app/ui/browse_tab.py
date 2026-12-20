"""모델 찾기 탭: 허깅페이스에서 카테고리별로 모델을 찾고, 이 컴퓨터에 맞는 파일을 골라 다운로드한다."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget,
)

from ..core.hardware import SystemInfo, format_bytes
from ..core.hf_client import (
    Catalog, HFClient, HFError, HFModel, QuantFile, RepoFiles, detect_format, hint_matches, model_fit,
    parse_repo_ref, recommend_quant,
)
from ..core.recommender import Fit, ModelSpec, assess_fit
from ..core.settings import Settings
from .workers import run_in_background

SORTS = [("내 컴퓨터에 추천순", "recommended"), ("다운로드 많은 순", "downloads"),
         ("좋아요 많은 순", "likes"), ("최근 업데이트 순", "updated")]

QUANT_HELP = ("💡 같은 모델을 압축 정도(양자화)만 다르게 만든 파일들이에요. 숫자가 클수록(Q8 > Q6 > Q4 > Q2) "
              "품질이 좋지만 파일이 크고 느려요. 잘 모르면 ⭐ 추천 파일을 받으세요.")


PIPELINE_KO = {"text-generation": "텍스트 생성(대화)", "image-text-to-text": "이미지+텍스트 이해 → 텍스트",
               "feature-extraction": "임베딩(문서 검색용)", "sentence-similarity": "문장 유사도(임베딩)",
               "text2text-generation": "텍스트 변환", "automatic-speech-recognition": "음성 인식",
               "text-to-speech": "음성 합성", "text-to-image": "이미지 생성"}
FMT_KO = {"gguf": "GGUF (llama.cpp·Ollama·LM Studio)", "mlx": "MLX (Apple Silicon 전용)",
          "safetensors": "safetensors (vLLM)", "uzu": "uzu (Mirai, Apple Silicon 전용)"}


def _num(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


class _SortItem(QTableWidgetItem):
    """표시 텍스트와 별개로 숫자 기준 정렬."""

    def __init__(self, text: str, key):
        super().__init__(text)
        self.key = key

    def __lt__(self, other):
        if isinstance(other, _SortItem):
            return (self.key is None, self.key) < (other.key is None, other.key)
        return super().__lt__(other)


class BrowseTab(QWidget):
    download_requested = Signal(object, object, object)   # (HFModel, QuantFile, Optional[QuantFile] mmproj)
    ollama_pull_requested = Signal(str, str)              # (저장소, 양자화) → ollama pull hf.co/저장소:양자화
    uzu_pull_requested = Signal(str)                      # 저장소 → mirai가 직접 받는다
    run_requested = Signal(str)                           # 이미 받은 파일 경로 → 서버 탭에서 바로 실행

    def __init__(self, settings: Settings, client: HFClient, save_settings):
        super().__init__()
        self.settings = settings
        self.client = client
        self.save_settings = save_settings
        self.catalog: Catalog = client.catalog
        self.system: Optional[SystemInfo] = None
        self.models: list[HFModel] = []
        self.current: Optional[HFModel] = None
        self.files: Optional[RepoFiles] = None
        self._search_seq = 0
        self._detail_seq = 0
        self.fmt = settings.hf_format or "gguf"
        self.ollama_available = False
        self.uzu_available = False
        self.uzu_catalog: Optional[dict] = None   # 설치된 uzu가 받을 수 있는 모델 (저장소 열쇠 → 체크포인트). None: 아직 모름
        self.uzu_version = ""
        self._want_hint = ""            # 직접 입력에 들어 있던 파일·양자화
        self._summary_orig = ""
        self._summary_ko = ""
        # 이미 받은 파일 찾기: (저장소, 파일) → 로컬 경로 (메인 창이 내 모델 목록으로 채워 줌)
        self.local_path_for: Callable[[str, QuantFile], Optional[str]] = lambda repo, q: None

        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)
        split.addWidget(self._build_sidebar())
        split.addWidget(self._build_results())
        split.addWidget(self._build_detail())
        split.setChildrenCollapsible(False)
        # 가운데(검색·모델 목록)를 가장 넓게: 왼쪽 카테고리는 좁게, 오른쪽 상세는 그다음
        split.setSizes([190, 640, 450])
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 3)
        split.setStretchFactor(2, 2)

        self.cat_list.setCurrentRow(0)

    # ------------------------------------------------------------------ UI
    def _build_sidebar(self) -> QWidget:
        w = QWidget()
        w.setMaximumWidth(240)     # 긴 형식 이름이 카테고리 칸을 넓혀 모델 목록을 좁히지 않게
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        title = QLabel("카테고리")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        self.cat_list = QListWidget()
        for c in self.catalog.categories:
            it = QListWidgetItem(c.label)
            it.setData(Qt.UserRole, c.id)
            it.setToolTip(c.description)
            self.cat_list.addItem(it)
        self.cat_list.currentRowChanged.connect(lambda _: self.search())
        lay.addWidget(self.cat_list, 1)

        self.trusted_cb = QCheckBox("검증된 제작자만")
        self.trusted_cb.setToolTip("공식 개발사와 널리 쓰이는 변환 제작자(unsloth, bartowski 등)의 모델만 보여줘요.")
        self.trusted_cb.setChecked(self.settings.hf_trusted_only)
        self.risky_cb = QCheckBox("탈옥·성인용 변형 숨기기")
        self.risky_cb.setToolTip("uncensored, abliterated 같은 안전장치를 없앤 변형 모델을 숨겨요.")
        self.risky_cb.setChecked(self.settings.hf_hide_risky)
        for cb in (self.trusted_cb, self.risky_cb):
            cb.toggled.connect(self._on_filter_changed)
            lay.addWidget(cb)
        lay.addWidget(QLabel("<b>모델 형식</b>"))
        self.fmt_combo = QComboBox()
        self.fmt_combo.setToolTip("쓰려는 실행 엔진에 맞는 형식을 고르세요. 잘 모르면 GGUF예요.")
        self.fmt_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.fmt_combo.setMinimumContentsLength(10)
        self.fmt_combo.activated.connect(lambda i: self.set_format(self.fmt_combo.itemData(i)))
        lay.addWidget(self.fmt_combo)
        self.set_format_options([("gguf", "GGUF — llama.cpp·Ollama·LM Studio 등")])
        return w

    def select_category(self, cat_id: str) -> None:
        for i in range(self.cat_list.count()):
            if self.cat_list.item(i).data(Qt.UserRole) == cat_id:
                self.cat_list.setCurrentRow(i)
                return

    def set_format_options(self, options: list[tuple[str, str]]) -> None:
        """런처 설치 상태에 따라 고를 수 있는 형식 목록을 바꾼다."""
        self.fmt_combo.blockSignals(True)
        self.fmt_combo.clear()
        for fmt, label in options:
            self.fmt_combo.addItem(label, fmt)
        idx = self.fmt_combo.findData(self.fmt)
        if idx < 0:
            self.fmt = "gguf"
            idx = 0
        self.fmt_combo.setCurrentIndex(idx)
        self.fmt_combo.blockSignals(False)

    def set_format(self, fmt: str) -> None:
        idx = self.fmt_combo.findData(fmt)
        if idx < 0:
            return
        self.fmt_combo.setCurrentIndex(idx)
        if fmt == self.fmt:
            return
        self.fmt = fmt
        self.settings.hf_format = fmt
        self.save_settings()
        self.search()

    def _build_results(self) -> QWidget:
        w = QWidget()
        w.setMinimumWidth(520)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        direct = QFrame()
        direct.setObjectName("card")
        dl = QVBoxLayout(direct)
        dl.setContentsMargins(10, 8, 10, 8)
        dl.addWidget(QLabel("<b>🔗 허깅페이스 모델 직접 입력</b>"))
        drow = QHBoxLayout()
        self.repo_edit = QLineEdit()
        self.repo_edit.setPlaceholderText("예: AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF  (허깅페이스 주소를 붙여 넣어도 돼요)")
        self.repo_edit.setClearButtonEnabled(True)
        self.repo_edit.returnPressed.connect(self.lookup)
        look = QPushButton("정보 보기")
        look.setObjectName("primary")
        look.clicked.connect(self.lookup)
        drow.addWidget(self.repo_edit, 1)
        drow.addWidget(look)
        dl.addLayout(drow)
        self.lookup_lbl = QLabel("모델 정보와 이 컴퓨터에서 돌아가는지 확인하고, 받기·실행까지 할 수 있어요.")
        self.lookup_lbl.setObjectName("hint")
        self.lookup_lbl.setWordWrap(True)
        dl.addWidget(self.lookup_lbl)
        lay.addWidget(direct)

        bar = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("모델 이름으로 검색 (예: qwen, gemma, exaone)")
        self.search_edit.returnPressed.connect(self.search)
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMinimumWidth(240)
        self.search_edit.setMinimumHeight(34)
        go = QPushButton("검색")
        go.setObjectName("primary")
        go.clicked.connect(self.search)
        self.sort_combo = QComboBox()
        for label, v in SORTS:
            self.sort_combo.addItem(label, v)
        self.sort_combo.currentIndexChanged.connect(lambda _: self.search())
        refresh = QPushButton("↻")
        refresh.setToolTip("허깅페이스에서 새로 불러오기 (캐시 무시)")
        refresh.clicked.connect(lambda: self.search(use_cache=False))
        bar.addWidget(self.search_edit, 1)
        bar.addWidget(go)
        lay.addLayout(bar)

        # 정렬·새로고침은 설명 줄 옆으로 (검색창을 넓게 쓰도록)
        self.cat_desc = QLabel("")
        self.cat_desc.setObjectName("hint")
        self.cat_desc.setWordWrap(True)
        bar2 = QHBoxLayout()
        bar2.addWidget(self.cat_desc, 1)
        bar2.addWidget(self.sort_combo)
        bar2.addWidget(refresh)
        lay.addLayout(bar2)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["모델", "크기", "이 컴퓨터", "다운로드", "좋아요", "업데이트"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(False)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in range(1, 6):
            h.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_select)
        lay.addWidget(self.table, 1)

        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("hint")
        self.status_lbl.setWordWrap(True)
        lay.addWidget(self.status_lbl)
        return w

    def _build_detail(self) -> QWidget:
        w = QFrame()
        w.setObjectName("card")
        lay = QVBoxLayout(w)
        self.d_title = QLabel("모델을 선택하면 자세한 정보가 나와요.")
        self.d_title.setObjectName("sectionTitle")
        self.d_title.setWordWrap(True)
        self.d_title.setTextFormat(Qt.RichText)
        self.d_title.setOpenExternalLinks(True)
        lay.addWidget(self.d_title)
        self.d_meta = QLabel("")
        self.d_meta.setWordWrap(True)
        self.d_meta.setTextFormat(Qt.RichText)
        lay.addWidget(self.d_meta)
        self.d_fit = QLabel("")
        self.d_fit.setWordWrap(True)
        self.d_fit.setTextFormat(Qt.RichText)
        lay.addWidget(self.d_fit)
        self.d_summary = QTextBrowser()
        self.d_summary.setOpenExternalLinks(True)
        self.d_summary.setMaximumHeight(150)
        lay.addWidget(self.d_summary)
        self.ko_cb = QCheckBox("설명을 한국어로 번역해서 보기 (구글 번역)")
        self.ko_cb.setToolTip("허깅페이스 모델 카드의 공개된 설명만 번역해요.")
        self.ko_cb.setChecked(self.settings.hf_translate)
        self.ko_cb.toggled.connect(self._on_translate_toggled)
        lay.addWidget(self.ko_cb)

        files_title = QLabel("파일 고르기")
        files_title.setObjectName("sectionTitle")
        lay.addWidget(files_title)
        help_lbl = QLabel(QUANT_HELP)
        help_lbl.setObjectName("hint")
        help_lbl.setWordWrap(True)
        lay.addWidget(help_lbl)
        self.f_table = QTableWidget(0, 3)
        self.f_table.setHorizontalHeaderLabels(["양자화", "크기", "이 컴퓨터"])
        self.f_table.verticalHeader().setVisible(False)
        self.f_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.f_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.f_table.setSelectionMode(QAbstractItemView.SingleSelection)
        fh = self.f_table.horizontalHeader()
        fh.setSectionResizeMode(0, QHeaderView.Stretch)
        fh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        fh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.f_table.itemSelectionChanged.connect(self._update_download_btn)
        lay.addWidget(self.f_table, 1)

        self.mmproj_cb = QCheckBox("비전 파일(mmproj)도 함께 받기 — 이미지 입력에 필요")
        self.mmproj_cb.setChecked(True)
        self.mmproj_cb.hide()
        lay.addWidget(self.mmproj_cb)
        self.run_after_cb = QCheckBox("다 받으면 바로 서버 실행")
        self.run_after_cb.setToolTip("받기가 끝나면 서버 탭에서 이 모델로 서버를 바로 켜요.")
        self.run_after_cb.setChecked(self.settings.hf_run_after)
        self.run_after_cb.toggled.connect(self._on_run_after_toggled)
        lay.addWidget(self.run_after_cb)
        btns = QHBoxLayout()
        self.run_btn = QPushButton("▶ 받은 파일 실행")
        self.run_btn.setObjectName("primary")
        self.run_btn.setToolTip("이미 받아 둔 파일이에요. 서버 탭에서 바로 실행해요.")
        self.run_btn.clicked.connect(self._run_local)
        self.run_btn.hide()
        btns.addWidget(self.run_btn)
        self.rec_btn = QPushButton("⭐ 추천 파일 받기")
        self.rec_btn.setObjectName("primary")
        self.rec_btn.clicked.connect(self._download_recommended)
        self.dl_btn = QPushButton("⬇ 선택한 파일 받기")
        self.dl_btn.clicked.connect(self._download_selected)
        self.ollama_btn = QPushButton("🦙 Ollama로 받기")
        self.ollama_btn.setToolTip("선택한 파일을 Ollama에 바로 받아요 (ollama pull hf.co/…). Ollama 앱·연동 도구에서 바로 쓸 수 있어요.")
        self.ollama_btn.clicked.connect(self._ollama_pull)
        self.ollama_btn.hide()
        self.page_btn = QPushButton("허깅페이스에서 보기")
        self.page_btn.clicked.connect(lambda: self.current and QDesktopServices.openUrl(QUrl(self.current.url)))
        for b in (self.rec_btn, self.dl_btn, self.page_btn):
            b.setEnabled(False)
        # 버튼을 두 줄로: 한 줄이면 상세 칸의 최소 폭이 커져 가운데 모델 목록이 좁아진다
        btns.addWidget(self.rec_btn)
        btns.addWidget(self.dl_btn)
        btns2 = QHBoxLayout()
        btns2.addWidget(self.ollama_btn)
        btns2.addStretch(1)
        btns2.addWidget(self.page_btn)
        lay.addLayout(btns)
        lay.addLayout(btns2)
        return w

    # ------------------------------------------------------------------ 검색
    def set_system(self, info: SystemInfo) -> None:
        first = self.system is None
        self.system = info
        if first:
            self.search()

    def _on_filter_changed(self) -> None:
        self.settings.hf_trusted_only = self.trusted_cb.isChecked()
        self.settings.hf_hide_risky = self.risky_cb.isChecked()
        self.save_settings()
        self.search()

    def _category_id(self) -> Optional[str]:
        it = self.cat_list.currentItem()
        return it.data(Qt.UserRole) if it else None

    def search(self, use_cache: bool = True) -> None:
        cat_id = self._category_id()
        if cat_id:
            cat = self.catalog.get(cat_id)
            self.cat_desc.setText(f"{cat.icon} {cat.description}")
        text = self.search_edit.text()
        self._search_seq += 1
        seq = self._search_seq
        self.status_lbl.setText("허깅페이스에서 찾는 중…")
        system = self.system
        kwargs = dict(category=cat_id, text=text, fmt=self.fmt, system=system, hide_risky=self.risky_cb.isChecked(),
                      trusted_only=self.trusted_cb.isChecked(), sort=self.sort_combo.currentData(),
                      use_cache=use_cache)
        run_in_background(lambda: self.client.search(**kwargs),
                          lambda res: seq == self._search_seq and self._show_results(res),
                          lambda e: seq == self._search_seq and self._show_error(e))

    def _show_error(self, e: Exception) -> None:
        msg = str(e) if isinstance(e, HFError) else f"모델 목록을 가져오지 못했어요: {e}"
        self.status_lbl.setText("⚠️ " + msg)

    def _show_results(self, models: list[HFModel]) -> None:
        # 선택을 먼저 지워야 새 목록의 첫 줄을 선택할 때 상세 정보가 갱신된다
        # (같은 줄 번호가 이미 선택돼 있으면 선택 변경 신호가 오지 않음)
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.blockSignals(False)
        self._clear_detail()
        self.models = models
        self.table.setRowCount(len(models))
        for row, m in enumerate(models):
            fit = model_fit(m, self.system, self.fmt)
            trusted = self.catalog.is_trusted(m.author)
            icons = ("🛠" if m.supports_tools else "") + ("👁" if m.is_vision else "") + ("🔒" if m.gated else "")
            name = QTableWidgetItem(f"{m.name}  {icons}".rstrip())
            name.setToolTip(f"{m.id}\n제작자: {m.author}{' ✔ 검증됨' if trusted else ''}\n"
                            "🛠 도구 호출 지원  👁 이미지 이해  🔒 로그인 필요")
            name.setData(Qt.UserRole, row)
            sub = f"{'✔ ' if trusted else ''}{m.author}"
            name.setText(f"{m.name}  {icons}\n{sub}".strip())
            p = m.params_b
            size = _SortItem(f"{p:.1f}B" if p and p < 10 else (f"{p:.0f}B" if p else "?"), p)
            fit_item = _SortItem(fit.badge if fit else "?", {Fit.COMFORTABLE: 0, Fit.SLOW: 1,
                                                              Fit.INSUFFICIENT: 2}.get(fit, 3))
            if fit and m.estimated_spec():
                fit_item.setToolTip(f"Q4_K_M 기준 예상 파일 크기 {format_bytes(m.estimated_spec().file_size)}")
            days = m.days_since_update()
            upd = _SortItem("—" if days is None else (f"{days}일 전" if days < 60 else f"{days // 30}개월 전"),
                            days)
            cells = [name, size, fit_item, _SortItem(_num(m.downloads), -m.downloads),
                     _SortItem(_num(m.likes), -m.likes), upd]
            for col, it in enumerate(cells):
                if col:
                    it.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, it)
        self.table.resizeRowsToContents()
        self._mark_uzu_rows()
        if models:
            self.status_lbl.setText(f"{len(models)}개 모델 · 🛠 도구 호출  👁 이미지 이해  🔒 로그인 필요 · ✔ 검증된 제작자")
            self.table.selectRow(0)
        else:
            self.status_lbl.setText("조건에 맞는 모델이 없어요. 검색어나 필터를 바꿔 보세요.")
            self._clear_detail()

    # ------------------------------------------------------------------ 상세
    def _clear_detail(self) -> None:
        self._detail_seq += 1  # 이전 모델의 파일 목록이 늦게 도착해도 무시
        self.current = None
        self.files = None
        self.d_title.setText("모델을 선택하면 자세한 정보가 나와요.")
        self.d_meta.setText("")
        self.d_fit.setText("")
        self.d_summary.clear()
        self._summary_orig = self._summary_ko = ""
        self.run_btn.hide()
        self.f_table.setRowCount(0)
        self.mmproj_cb.hide()
        for b in (self.rec_btn, self.dl_btn, self.page_btn):
            b.setEnabled(False)

    def _on_select(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        m = self.models[rows[0].row()]
        if self.current and self.current.id == m.id:
            return
        self.current = m
        self.files = None
        self.d_title.setText(f"<a href='{m.url}'>{html.escape(m.id)}</a>")
        meta = []
        if m.params_b:
            meta.append(f"파라미터 {m.params_b:.1f}B")
        if m.context_length:
            meta.append(f"최대 문맥 {m.context_length:,}")
        if m.architecture:
            meta.append(html.escape(m.architecture))
        if m.license:
            meta.append(f"라이선스 {html.escape(m.license)}")
        if m.supports_tools:
            meta.append("🛠 도구 호출(코딩 에이전트) 지원")
        if m.is_vision:
            meta.append("👁 이미지 이해")
        if m.gated:
            meta.append("🔒 허깅페이스 로그인·동의 필요")
        if m.pipeline:
            meta.append(f"용도: {html.escape(PIPELINE_KO.get(m.pipeline, m.pipeline))}")
        if m.base_model:
            meta.append(f"원본: {html.escape(m.base_model)}")
        meta.append(f"내려받기 {_num(m.downloads)} · 좋아요 {_num(m.likes)}")
        if m.is_embedding:
            meta.append("📚 임베딩 전용 (대화 불가)")
        self.d_meta.setText(" · ".join(meta))
        self.d_summary.setPlainText("설명을 불러오는 중…")
        self.f_table.setRowCount(0)
        self.page_btn.setEnabled(True)
        self.rec_btn.setEnabled(False)
        self.dl_btn.setEnabled(False)
        self._detail_seq += 1
        seq = self._detail_seq
        repo = m.id
        fmt = self.fmt
        run_in_background(lambda: self.client.list_files(repo, fmt=fmt),
                          lambda f: seq == self._detail_seq and self._show_files(f),
                          lambda e: seq == self._detail_seq and self._files_error(e))
        run_in_background(lambda: self.client.readme_summary(repo),
                          lambda s: seq == self._detail_seq and self._show_summary(s),
                          lambda e: None)

    # ---- 설명 (한국어 번역)
    def _show_summary(self, text: str) -> None:
        self._summary_orig, self._summary_ko = text or "", ""
        if not text:
            self.d_summary.setPlainText("모델 카드에 설명이 없어요. [허깅페이스에서 보기]로 확인해 주세요.")
            return
        if not self.ko_cb.isChecked():
            self.d_summary.setPlainText(text)
            return
        self.d_summary.setPlainText("한국어로 번역하는 중…\n\n" + text)
        self._translate(text)

    def _translate(self, text: str) -> None:
        from ..core.translate import translate_ko
        seq = self._detail_seq
        cache = self.client.cache_dir if hasattr(self.client, "cache_dir") else None
        run_in_background(lambda: translate_ko(text, cache_dir=cache),
                          lambda ko: seq == self._detail_seq and self._on_translated(text, ko),
                          lambda e: seq == self._detail_seq and self.d_summary.setPlainText(text))

    def _on_translated(self, orig: str, ko: str) -> None:
        if orig != self._summary_orig:
            return
        self._summary_ko = ko
        if self.ko_cb.isChecked():
            self.d_summary.setPlainText((ko + "\n\n(자동 번역 — 원문은 체크를 끄면 보여요)") if ko
                                        else orig + "\n\n(번역하지 못해서 원문을 보여 드려요)")

    def _on_translate_toggled(self, on: bool) -> None:
        self.settings.hf_translate = on
        self.save_settings()
        if not self._summary_orig:
            return
        if on and self._summary_ko:
            self._on_translated(self._summary_orig, self._summary_ko)
        elif on:
            self._show_summary(self._summary_orig)
        else:
            self.d_summary.setPlainText(self._summary_orig)

    def _on_run_after_toggled(self, on: bool) -> None:
        self.settings.hf_run_after = on
        self.save_settings()

    # ---- 직접 입력
    def lookup(self) -> None:
        text = self.repo_edit.text()
        if not text.strip():
            return
        try:
            repo, hint = parse_repo_ref(text)
        except ValueError as e:
            self.lookup_lbl.setText("⚠️ " + str(e))
            return
        self.lookup_lbl.setText(f"{html.escape(repo)} 정보를 불러오는 중…")
        self._search_seq += 1   # 진행 중인 검색 결과가 늦게 와도 덮어쓰지 않게
        seq = self._search_seq
        run_in_background(lambda: self.client.model_info(repo),
                          lambda m: seq == self._search_seq and self._show_lookup(m, hint),
                          lambda e: seq == self._search_seq and self.lookup_lbl.setText(
                              "⚠️ " + (str(e) if isinstance(e, HFError) else f"정보를 가져오지 못했어요: {e}")))

    def _show_lookup(self, m: HFModel, hint: str) -> None:
        fmt = detect_format(m)
        usable = self.fmt_combo.findData(fmt) >= 0
        if usable and fmt != self.fmt:
            self.fmt_combo.setCurrentIndex(self.fmt_combo.findData(fmt))
            self.fmt = fmt
            self.settings.hf_format = fmt
            self.save_settings()
        elif not usable:
            self.fmt = fmt   # 정보와 파일은 보여 주되, 실행할 엔진이 없다고 알린다
        self._want_hint = hint
        msg = f"✅ {html.escape(m.id)} · 형식 {FMT_KO.get(fmt, fmt)}"
        if not usable:
            msg += " — ⚠️ 이 형식을 실행할 엔진이 이 컴퓨터에 없거나 설치되지 않았어요 ([런처] 탭 확인)."
        self.lookup_lbl.setText(msg)
        self._show_results([m])
        self.status_lbl.setText("직접 입력한 모델이에요. 검색 결과로 돌아가려면 [검색]을 누르세요.")

    def _files_error(self, e: Exception) -> None:
        self.d_summary.append("\n⚠️ " + (str(e) if isinstance(e, HFError) else f"파일 목록 오류: {e}"))

    def _show_files(self, files: RepoFiles) -> None:
        self.files = files
        m = self.current
        params = m.params_b * 1e9 if m and m.params_b else None
        rec = recommend_quant(files, self.system, params, n_ctx_train=m.context_length) if self.system else None
        self.f_table.setRowCount(len(files.quants))
        rec_row = None
        for row, q in enumerate(files.quants):
            label = q.quant + (f"  (분할 {len(q.paths)}개)" if q.is_split else "")
            if rec is q:
                label = "⭐ " + label + "  추천"
                rec_row = row
            it = QTableWidgetItem(label)
            it.setToolTip("\n".join(q.paths))
            size = QTableWidgetItem(format_bytes(q.size))
            size.setTextAlignment(Qt.AlignCenter)
            fit_txt = "?"
            if self.system:
                fr = assess_fit(self.system, ModelSpec(file_size=q.size, n_ctx_train=m.context_length), 8192)
                fit_txt = fr.fit.badge
                size.setToolTip(fr.reason)
            fit_item = QTableWidgetItem(fit_txt)
            fit_item.setTextAlignment(Qt.AlignCenter)
            for col, x in enumerate((it, size, fit_item)):
                self.f_table.setItem(row, col, x)
        self.mmproj_cb.setVisible(bool(files.mmproj))
        if files.mmproj:
            self.mmproj_cb.setText(f"비전 파일(mmproj, {format_bytes(files.mmproj[0].size)})도 함께 받기 — 이미지 입력에 필요")
        self.rec_btn.setEnabled(rec is not None)
        self.rec_btn.setToolTip("" if rec else "이 컴퓨터에서 쾌적하게 돌아가는 파일이 없어요. 더 작은 모델을 찾아 보세요.")
        want_row = next((i for i, q in enumerate(files.quants) if hint_matches(q, self._want_hint)), None)
        self._want_hint = ""
        if want_row is not None:
            self.f_table.selectRow(want_row)
        elif rec_row is not None:
            self.f_table.selectRow(rec_row)
        self._render_fit(files, rec)
        if not files.quants:
            what = {"gguf": "GGUF 모델 파일", "mlx": "MLX 모델", "safetensors": "safetensors 모델",
                    "uzu": "uzu 모델"}.get(self.fmt, "모델")
            self.d_summary.append(f"\n⚠️ 이 저장소에는 받을 수 있는 {what}이 없어요.")
        elif self.fmt == "uzu":
            if self._uzu_checkpoint(m.id) is None and self.uzu_catalog is not None:
                self.d_summary.append(f"\n⚠️ 설치된 uzu({self.uzu_version or '현재 버전'})는 이 모델을 아직 몰라요 "
                                      "(받으면 'Model not found'). [런처] 탭에서 uzu를 업데이트하면 받을 수 있을지도 몰라요.")
            else:
                self.d_summary.append("\nℹ️ uzu 모델은 uzu(mirai)가 직접 받아 ~/.cache/mirai 에 저장해요. "
                                      "[⬇️ 받기]를 누르면 [런처] 탭에서 받는 과정이 보여요.")
        elif self.fmt != "gguf":
            self.d_summary.append("\nℹ️ 이 형식은 저장소의 모델 폴더 전체(설정·토크나이저 포함)를 받아요.")
        self._update_download_btn()

    def _render_fit(self, files: RepoFiles, rec: Optional[QuantFile]) -> None:
        """이 컴퓨터에서 돌아가는지 한눈에: 추천 파일과 가장 작은 파일 기준."""
        if not self.system or not files.quants:
            self.d_fit.setText("")
            return
        m = self.current
        ram = format_bytes(self.system.total_ram) if getattr(self.system, "total_ram", 0) else ""
        head = f"<b>이 컴퓨터{f'(메모리 {ram})' if ram else ''}에서</b>: "
        best = rec or files.quants[0]
        bfr = assess_fit(self.system, ModelSpec(file_size=best.size, n_ctx_train=m.context_length if m else None), 8192)
        for row in range(self.table.rowCount()):   # 목록의 '이 컴퓨터' 칸도 실제 파일 기준으로 맞춘다
            it = self.table.item(row, 0)
            if it is not None and m and 0 <= it.data(Qt.UserRole) < len(self.models) and \
                    self.models[it.data(Qt.UserRole)].id == m.id and self.table.item(row, 2):
                self.table.item(row, 2).setText(bfr.fit.badge + (f" ({best.quant})" if rec else ""))
                self.table.item(row, 2).setToolTip(f"{best.quant} {format_bytes(best.size)} 기준 — {bfr.reason}")
        if rec:
            fr = assess_fit(self.system, ModelSpec(file_size=rec.size, n_ctx_train=m.context_length if m else None), 8192)
            self.d_fit.setText(head + f"{fr.fit.badge} — ⭐ 추천 파일 <b>{html.escape(rec.quant)}</b> "
                               f"({format_bytes(rec.size)}). {html.escape(fr.reason)}")
            return
        small = files.quants[0]
        fr = assess_fit(self.system, ModelSpec(file_size=small.size, n_ctx_train=m.context_length if m else None), 4096)
        self.d_fit.setText(head + f"{fr.fit.badge} — 가장 작은 파일 {html.escape(small.quant)}"
                           f"({format_bytes(small.size)})도 쾌적하게 돌리기 어려워요. {html.escape(fr.reason)}")

    def _run_local(self) -> None:
        q = self._selected_quant()
        if q and self.current:
            p = self.local_path_for(self.current.id, q)
            if p:
                self.run_requested.emit(p)

    def _uzu_checkpoint(self, repo: str) -> Optional[str]:
        """uzu로 받을 때 넘길 ID. 목록을 아직 모르면 저장소 이름 그대로, 목록에 없으면 None."""
        if self.uzu_catalog is None:
            return repo
        from ..core.launchers.uzu import repo_key
        return self.uzu_catalog.get(repo_key(repo))

    def set_uzu_catalog(self, catalog: Optional[dict], version: str = "") -> None:
        self.uzu_catalog = catalog if catalog else None   # 비어 있으면(읽기 실패) 막지 않는다
        self.uzu_version = version
        if self.fmt == "uzu" and self.models:
            self._mark_uzu_rows()
            self._update_download_btn()

    def _mark_uzu_rows(self) -> None:
        if self.fmt != "uzu" or self.uzu_catalog is None:
            return
        for row in range(self.table.rowCount()):
            it = self.table.item(row, 0)
            if it is None:
                continue
            idx = it.data(Qt.UserRole)
            if not isinstance(idx, int) or not 0 <= idx < len(self.models):
                continue
            ok = self._uzu_checkpoint(self.models[idx].id) is not None
            first = it.text().split("\n", 1)
            label = first[0].replace("  ⛔ uzu 업데이트 필요", "")
            if not ok:
                label += "  ⛔ uzu 업데이트 필요"
            it.setText(label + ("\n" + first[1] if len(first) > 1 else ""))
            it.setToolTip(it.toolTip().split("\n⛔")[0] + ("" if ok else
                          f"\n⛔ 설치된 uzu({self.uzu_version})가 모르는 모델이에요. 받으면 'Model not found'가 나요."))

    def _selected_quant(self) -> Optional[QuantFile]:
        rows = self.f_table.selectionModel().selectedRows() if self.files else []
        return self.files.quants[rows[0].row()] if rows else None

    def _update_download_btn(self) -> None:
        q = self._selected_quant()
        self.dl_btn.setEnabled(q is not None)
        if self.fmt == "uzu" and self.current is not None and self._uzu_checkpoint(self.current.id) is None:
            for b in (self.dl_btn, self.rec_btn):
                b.setEnabled(False)
                b.setToolTip(f"설치된 uzu({self.uzu_version})가 이 모델을 몰라요. [런처] 탭에서 uzu를 업데이트해 주세요.")
        local = self.local_path_for(self.current.id, q) if (q is not None and self.current) else None
        self.run_btn.setVisible(bool(local))
        self.dl_btn.setText("⬇ 다시 받기" if local else "⬇ 선택한 파일 받기")
        self.ollama_btn.setVisible(self.ollama_available and self.fmt == "gguf")
        self.ollama_btn.setEnabled(q is not None and not q.is_split)
        if q is not None and q.is_split:
            self.ollama_btn.setToolTip("분할된 파일은 Ollama로 바로 받을 수 없어요.")

    def _ollama_pull(self) -> None:
        q = self._selected_quant()
        if q and self.current:
            self.ollama_pull_requested.emit(self.current.id, q.quant)

    def _mmproj_choice(self) -> Optional[QuantFile]:
        if self.files and self.files.mmproj and self.mmproj_cb.isChecked():
            for pref in ("F16", "BF16"):
                for mm in self.files.mmproj:
                    if mm.quant == pref:
                        return mm
            return self.files.mmproj[0]
        return None

    def _download_recommended(self) -> None:
        if self.fmt == "uzu" and self.current:
            cp = self._uzu_checkpoint(self.current.id)
            if cp:
                self.uzu_pull_requested.emit(cp)
            return
        if not (self.files and self.current and self.system):
            return
        m = self.current
        rec = recommend_quant(self.files, self.system, m.params_b * 1e9 if m.params_b else None,
                              n_ctx_train=m.context_length)
        if rec:
            self.download_requested.emit(m, rec, self._mmproj_choice())

    def _download_selected(self) -> None:
        q = self._selected_quant()
        if q and self.current and self.fmt == "uzu":
            cp = self._uzu_checkpoint(self.current.id)
            if cp:
                self.uzu_pull_requested.emit(cp)
        elif q and self.current:
            self.download_requested.emit(self.current, q, self._mmproj_choice())
