"""도움말 → 앱 소개: 앱 설명, 탭별 기능, 버전별 추가 기능 (app/data/changelog.json)."""

from __future__ import annotations

import html
import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTabWidget, QTextBrowser, QVBoxLayout

from .. import __version__

CHANGELOG_PATH = Path(__file__).resolve().parent.parent / "data" / "changelog.json"


def load_changelog() -> dict:
    try:
        return json.loads(CHANGELOG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"intro": "", "features": [], "versions": []}


def _ver(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in v.split("."))


def changes_since(old: str, data: dict | None = None) -> list[dict]:
    """old 버전 다음부터 지금 버전까지 추가된 기능 (새 버전으로 처음 켰을 때 안내용)."""
    data = data or load_changelog()
    return [v for v in data.get("versions", []) if _ver(old) < _ver(v["version"]) <= _ver(__version__)]


def versions_html(versions: list[dict]) -> str:
    out = []
    for v in versions:
        out.append(f"<h3>v{html.escape(v['version'])} <span style='color:gray; font-weight:normal'>"
                   f"({html.escape(v.get('date', ''))})</span></h3><ul>")
        out += [f"<li>{html.escape(c)}</li>" for c in v.get("changes", [])]
        out.append("</ul>")
    return "".join(out)


class AboutDialog(QDialog):
    def __init__(self, parent=None, start_tab: int = 0):
        super().__init__(parent)
        self.setWindowTitle("라마런처 소개")
        self.resize(620, 560)
        data = load_changelog()
        lay = QVBoxLayout(self)
        self.tabs = QTabWidget()

        intro = QTextBrowser()
        intro.setOpenExternalLinks(True)
        rows = "".join(f"<tr><td style='padding:4px 12px 4px 0; white-space:nowrap'><b>{html.escape(n)}</b></td>"
                       f"<td style='padding:4px 0'>{html.escape(d)}</td></tr>" for n, d in data.get("features", []))
        intro.setHtml(
            f"<h2>🦙 라마런처 (LlamaLauncher) <span style='font-weight:normal'>v{__version__}</span></h2>"
            f"<p>{html.escape(data.get('intro', ''))}</p><h3>할 수 있는 일</h3><table>{rows}</table>"
            "<p style='color:gray'>모델: Hugging Face · 실행 엔진: llama.cpp · Ollama · LM Studio · KoboldCpp · "
            "MLX-LM · oMLX · Unsloth · vLLM 등<br>"
            "<a href='https://github.com/KimYounghwan/llamalauncher'>github.com/KimYounghwan/llamalauncher</a></p>")
        self.tabs.addTab(intro, "앱 소개")

        news = QTextBrowser()
        news.setHtml("<h2>버전별 추가 기능</h2>" + versions_html(data.get("versions", [])))
        self.tabs.addTab(news, "✨ 추가된 기능")
        self.tabs.setCurrentIndex(start_tab)
        lay.addWidget(self.tabs)

        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.button(QDialogButtonBox.Close).setText("닫기")
        box.rejected.connect(self.reject)
        box.accepted.connect(self.accept)
        lay.addWidget(box)
