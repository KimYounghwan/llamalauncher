"""화면 모드가 바뀌어도 카드 배경과 글자색이 맞아야 한다 (어두운 카드 위 검은 글씨 방지)."""

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication

from llamalauncher.app.ui.theme import apply_theme, dark_palette


def _card_bg(w):
    """런처 카드 안쪽 배경 픽셀 밝기와 이름 글자색 밝기."""
    w.tabs.setCurrentIndex(w.launchers_index)
    w.resize(1200, 860)
    w.show()
    for _ in range(30):
        QApplication.processEvents()
    card = next(iter(w.launchers.cards.values()))
    img = card.grab().toImage()
    bg = img.pixelColor(img.width() // 2, img.height() - 8).lightness()
    fg = card.title.palette().color(QPalette.WindowText).lightness()
    return bg, fg


def test_cards_follow_theme_switch(qapp, tmp_path, monkeypatch):
    from tests.test_manage import _window
    orig = QApplication.palette()
    try:
        QApplication.setPalette(dark_palette())                 # 밤: 어두운 모드에서 앱을 켬
        w = _window(qapp, tmp_path, monkeypatch)
        bg, fg = _card_bg(w)
        assert bg < 100 and fg > 150
        QApplication.setPalette(QApplication.style().standardPalette())   # 아침: 밝은 모드로 바뀜
        for _ in range(30):
            QApplication.processEvents()
        bg, fg = _card_bg(w)
        assert bg > 150 and fg < 100, (bg, fg)                  # 예전에는 bg가 어두운 채로 남았다
        QApplication.setPalette(dark_palette())                 # 다시 어둡게
        for _ in range(30):
            QApplication.processEvents()
        bg, fg = _card_bg(w)
        assert bg < 100 and fg > 150, (bg, fg)
        w.close()
    finally:
        QApplication.setPalette(orig)


def test_set_theme_restyles(qapp, tmp_path, monkeypatch):
    from tests.test_manage import _window
    orig = QApplication.palette()
    try:
        w = _window(qapp, tmp_path, monkeypatch)
        calls = []
        real = w.setStyleSheet
        monkeypatch.setattr(w, "setStyleSheet", lambda s: calls.append(s) or real(s))
        monkeypatch.setattr("llamalauncher.app.ui.theme.apply_theme",
                            lambda app, mode: app.setPalette(dark_palette() if mode == "dark" else app.style().standardPalette()))
        w.set_theme("dark")
        assert calls and calls[-1].strip().startswith("QLabel#pageTitle")
        n = len(calls)
        w._restyle_if_needed()                                  # 색이 그대로면 다시 적용하지 않는다
        assert len(calls) == n
        w.close()
    finally:
        QApplication.setPalette(orig)
