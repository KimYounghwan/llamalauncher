"""허깅페이스 저장소 요약 패널: 페이지 링크, 모델 정보(용도·원본·라이선스·인기), 모델 카드 설명(한국어 번역).

다운로드 탭과 내 모델 탭에서 받은 모델을 누르면 보여 준다.
"""

from __future__ import annotations

import html
from typing import Callable, Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout, QWidget

from ..core.hf_client import HF, HFModel
from ..core.settings import Settings
from .workers import run_in_background

PIPELINE_KO = {"text-generation": "텍스트 생성(대화)", "image-text-to-text": "이미지+텍스트 이해 → 텍스트",
               "feature-extraction": "임베딩(문서 검색용)", "sentence-similarity": "문장 유사도(임베딩)",
               "text2text-generation": "텍스트 변환", "automatic-speech-recognition": "음성 인식",
               "text-to-speech": "음성 합성", "text-to-image": "이미지 생성"}


def hf_url(repo: str) -> str:
    return f"{HF}/{repo}"


def open_hf_page(repo: str) -> None:
    if repo:
        QDesktopServices.openUrl(QUrl(hf_url(repo)))


def _num(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def meta_line(m: HFModel) -> str:
    """저장소 정보를 한 줄(HTML)로."""
    e = html.escape
    parts = []
    if m.pipeline:
        parts.append(f"용도: {e(PIPELINE_KO.get(m.pipeline, m.pipeline))}")
    if m.params_b:
        parts.append(f"크기: {m.params_b:.1f}B")
    if m.architecture:
        parts.append(f"구조: {e(m.architecture)}")
    if m.context_length:
        parts.append(f"최대 문맥 {m.context_length:,} 토큰")
    if m.base_model:
        parts.append(f"원본: <a href='{e(hf_url(m.base_model))}'>{e(m.base_model)}</a>")
    if m.license:
        parts.append(f"라이선스: {e(m.license)}")
    if m.supports_tools:
        parts.append("🛠 도구 호출")
    if m.gated:
        parts.append("🔒 로그인·동의 필요")
    parts.append(f"내려받기 {_num(m.downloads)} · 좋아요 {_num(m.likes)}")
    if m.last_modified:
        parts.append(f"업데이트 {e(m.last_modified[:10])}")
    return " · ".join(parts)


class RepoInfoPanel(QWidget):
    """저장소 하나의 요약. client가 없으면 링크만 보여 준다."""

    def __init__(self, settings: Settings, save_settings: Callable[[], None], client=None,
                 summary_height: int = 140):
        super().__init__()
        self.settings = settings
        self.save_settings = save_settings
        self.client = client
        self.repo = ""
        self._seq = 0
        self._orig = ""
        self._ko = ""

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        top = QHBoxLayout()
        self.title = QLabel()
        self.title.setTextFormat(Qt.RichText)
        self.title.setOpenExternalLinks(True)
        self.title.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.title.setWordWrap(True)
        top.addWidget(self.title, 1)
        self.page_btn = QPushButton("🤗 허깅페이스에서 보기")
        self.page_btn.setToolTip("이 모델의 허깅페이스 페이지를 브라우저로 열어요")
        self.page_btn.clicked.connect(lambda: open_hf_page(self.repo))
        top.addWidget(self.page_btn)
        lay.addLayout(top)
        self.meta = QLabel()
        self.meta.setObjectName("hint")
        self.meta.setWordWrap(True)
        self.meta.setTextFormat(Qt.RichText)
        self.meta.setOpenExternalLinks(True)
        self.meta.setTextInteractionFlags(Qt.TextBrowserInteraction)
        lay.addWidget(self.meta)
        self.summary = QTextBrowser()
        self.summary.setOpenExternalLinks(True)
        self.summary.setMaximumHeight(summary_height)
        lay.addWidget(self.summary)
        self.ko_cb = QCheckBox("설명을 한국어로 번역해서 보기 (구글 번역)")
        self.ko_cb.setChecked(settings.hf_translate)
        self.ko_cb.toggled.connect(self._on_translate_toggled)
        lay.addWidget(self.ko_cb)
        self.setVisible(False)

    # ------------------------------------------------------------------
    def show_repo(self, repo: str, subtitle: str = "") -> None:
        """repo의 요약을 불러와 보여 준다. 같은 저장소면 다시 받지 않는다."""
        if not repo:
            self.clear()
            return
        e = html.escape
        sub = f"<br><span style='color:gray'>{e(subtitle)}</span>" if subtitle else ""
        self.title.setText(f"<b>🤗 <a href='{e(hf_url(repo))}'>{e(repo)}</a></b>{sub}")
        self.setVisible(True)
        if repo == self.repo:
            return
        self.repo = repo
        self._seq += 1
        seq = self._seq
        self._orig = self._ko = ""
        self.ko_cb.setChecked(self.settings.hf_translate)
        if self.client is None:
            self.meta.setText("")
            self.summary.setPlainText("[🤗 허깅페이스에서 보기]로 모델 설명을 확인해 주세요.")
            return
        self.meta.setText("모델 정보를 불러오는 중…")
        self.summary.setPlainText("설명을 불러오는 중…")
        run_in_background(lambda: self.client.model_info(repo),
                          lambda m: seq == self._seq and self.meta.setText(meta_line(m)),
                          lambda e: seq == self._seq and self.meta.setText("모델 정보를 불러오지 못했어요 (인터넷 연결 확인)."))
        run_in_background(lambda: self.client.readme_summary(repo),
                          lambda s: seq == self._seq and self._show_summary(s),
                          lambda e: seq == self._seq and self._show_summary(""))

    def clear(self) -> None:
        """숨기기만 한다. 불러온 내용은 남겨 둬서, 같은 저장소를 다시 고르면 다시 받지 않는다."""
        self.setVisible(False)

    # ---- 설명 (한국어 번역)
    def _show_summary(self, text: str) -> None:
        self._orig, self._ko = text or "", ""
        if not text:
            self.summary.setPlainText("모델 카드에 설명이 없어요. [🤗 허깅페이스에서 보기]로 확인해 주세요.")
            return
        if not self.ko_cb.isChecked():
            self.summary.setPlainText(text)
            return
        self.summary.setPlainText("한국어로 번역하는 중…\n\n" + text)
        self._translate(text)

    def _translate(self, text: str) -> None:
        from ..core.translate import translate_ko
        seq = self._seq
        cache = getattr(self.client, "cache_dir", None)
        run_in_background(lambda: translate_ko(text, cache_dir=cache),
                          lambda ko: seq == self._seq and self._on_translated(text, ko),
                          lambda e: seq == self._seq and self.summary.setPlainText(text))

    def _on_translated(self, orig: str, ko: str) -> None:
        if orig != self._orig:
            return
        self._ko = ko
        if self.ko_cb.isChecked():
            self.summary.setPlainText((ko + "\n\n(자동 번역 — 원문은 체크를 끄면 보여요)") if ko
                                      else orig + "\n\n(번역하지 못해서 원문을 보여 드려요)")

    def _on_translate_toggled(self, on: bool) -> None:
        if self.settings.hf_translate != on:
            self.settings.hf_translate = on
            self.save_settings()
        if not self._orig:
            return
        if on and self._ko:
            self._on_translated(self._orig, self._ko)
        elif on:
            self._show_summary(self._orig)
        else:
            self.summary.setPlainText(self._orig)
