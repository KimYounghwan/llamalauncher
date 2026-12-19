"""메인 창: 탭 구성. 아직 만들지 않은 탭은 '준비 중'으로 표시한다."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QPalette
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QMessageBox, QTabWidget

from ..core.hf_client import HFClient, HFModel, QuantFile
from ..core.recommender import Fit, ModelSpec, assess_fit
from ..core.hardware import format_bytes
from ..core.secrets_store import get_hf_token
from ..core.server import ServerState
from ..core.settings import Settings
from .browse_tab import BrowseTab
from .chat_tab import ChatTab
from .dashboard import DashboardTab
from .downloads_tab import DownloadsTab
from .integrations_tab import IntegrationsTab
from .launchers_tab import LaunchersTab
from .models_tab import ModelsTab
from .server_tab import ServerTab

UPCOMING_TABS: list[tuple[str, int]] = []

STYLE = """
QLabel#pageTitle { font-size: 22px; font-weight: 700; }
QLabel#sectionTitle { font-size: 16px; font-weight: 600; }
QLabel#hint { color: palette(placeholder-text); }
QLabel#tierBanner {
    font-size: 15px; padding: 14px 16px; border-radius: 10px;
    background: rgba(80, 140, 255, 0.12); border: 1px solid rgba(80, 140, 255, 0.35);
}
QLabel#errorBanner {
    padding: 10px 12px; border-radius: 8px;
    background: rgba(219, 68, 55, 0.10); border: 1px solid rgba(219, 68, 55, 0.45);
}
QFrame#card {
    border-radius: 10px; padding: 6px;
    background: palette(base); border: 1px solid palette(mid);
}
QLabel#cardTitle { font-size: 13px; color: palette(placeholder-text); }
QLabel#cardValue { font-size: 16px; font-weight: 600; }
QLabel#cardDetail { font-size: 12px; color: palette(placeholder-text); }
QPushButton#primary {
    background: #1a73e8; color: white; font-weight: 600;
    border: none; border-radius: 6px; padding: 6px 14px;
}
QPushButton#primary:hover { background: #1765cc; }
QPushButton#primary:disabled { background: rgba(26, 115, 232, 0.35); }
QGroupBox { font-weight: 600; }
"""


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings):
        super().__init__()
        self.settings = settings
        from .. import __version__ as _ver
        self.setWindowTitle(f"라마런처 v{_ver} (LlamaLauncher)")
        self.resize(1200, 860)
        self.setStyleSheet(STYLE)
        # 스타일시트의 palette(...) 색은 적용할 때 한 번만 계산된다. 화면 모드(밝게↔어둡게)가 바뀌면
        # 다시 적용해야 카드 배경이 새 글자색과 맞는다 (안 하면 어두운 카드에 검은 글씨가 남는다).
        self._palette_key = self._current_palette_key()
        self._restyle_timer = QTimer(self, singleShot=True, interval=0)
        self._restyle_timer.timeout.connect(self._restyle_if_needed)
        hints = QApplication.styleHints()
        if hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(lambda *_: self._restyle_timer.start())

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.hf = HFClient(token=get_hf_token())
        self.dashboard = DashboardTab(Path(settings.models_dir))
        self.browse = BrowseTab(settings, self.hf, self.save_settings)
        self.downloads = DownloadsTab(settings, self.save_settings, self.hf)
        self.models = ModelsTab(settings, self.save_settings, self.hf)
        self.server = ServerTab(settings, self.save_settings)
        self.chat = ChatTab(settings, self.save_settings)
        self.launchers = LaunchersTab(settings, self.save_settings)
        self.dashboard.system_detected.connect(self.launchers.set_system)
        self.launchers.statuses_changed.connect(self._on_launcher_statuses)
        self.launchers.use_engine.connect(self._use_engine)
        self.launchers.find_models.connect(self._find_models_for)
        self.server.open_launchers.connect(lambda: self.tabs.setCurrentIndex(self.launchers_index))
        self.browse.ollama_pull_requested.connect(self._ollama_pull)
        self.integrations = IntegrationsTab()
        self.integrations.context_provider = self._integration_context
        self.integrations.go_to_server.connect(lambda: self.tabs.setCurrentIndex(self.server_index))
        self.integrations.agent_preset_requested.connect(self._agent_preset)
        self.integrations.find_models.connect(self._find_category)
        self.integrations.launch_dirs = settings.launch_dirs
        self.integrations.save_settings = self.save_settings
        self.integrations.start_server = self._start_server_for_tool
        self.integrations.server_active = lambda: self.server.controller.is_active
        self.integrations.detect_tools()
        self.server.name_for = self.models.display_name_for
        self.server.mmproj_for = self.models.mmproj_for
        self.server.library = lambda: self.models.models
        self.models.in_use = lambda p: self.server.controller.is_active and self.server.running.get("model_path") == p
        self.dashboard.system_detected.connect(self.server.set_system)
        self.dashboard.system_detected.connect(self.browse.set_system)
        self.dashboard.system_detected.connect(self.models.set_system)
        self.server.server_state_changed.connect(self._on_server_state)
        self.server.model_file_picked.connect(self.models.add_file)
        self.models.run_model.connect(self._run_model)
        self.models.models_changed.connect(self.server.refresh_model_names)
        self.chat.go_to_server.connect(lambda: self.tabs.setCurrentIndex(self.server_index))
        self.browse.download_requested.connect(self._on_download_requested)
        self.browse.run_requested.connect(self._run_and_start)
        self.browse.local_path_for = self._local_path_for
        self.downloads.auto_run.connect(self._run_and_start)
        self.server.redownload_requested.connect(self._redownload)
        self.server.update_engine_requested.connect(self._update_engine)
        self.server.open_chat.connect(lambda: self.tabs.setCurrentIndex(self.chat_index))
        self.downloads.in_use = lambda p: self.server.controller.is_active and self.server.running.get("model_path") == p
        self.downloads.files_deleted.connect(self._on_download_files_deleted)
        self.browse.uzu_pull_requested.connect(self._uzu_pull)
        self.downloads.run_model.connect(self._run_model)
        self.downloads.active_count_changed.connect(self._on_downloads_count)
        self.downloads.active_count_changed.connect(lambda _n: self.models.refresh_later())
        self.downloads.token_changed.connect(lambda tok: setattr(self.hf, "token", tok))

        self.tabs.addTab(self.dashboard, "📊 대시보드")
        self.tabs.addTab(self.browse, "🔍 모델 찾기")
        self.downloads_index = self.tabs.addTab(self.downloads, "⬇️ 다운로드")
        self.models_index = self.tabs.addTab(self.models, "📁 내 모델")
        self.server_index = self.tabs.addTab(self.server, "▶️ 서버")
        self.chat_index = self.tabs.addTab(self.chat, "💬 채팅 테스트")
        self.launchers_index = self.tabs.addTab(self.launchers, "🚀 런처")
        self.integrations_index = self.tabs.addTab(self.integrations, "🔌 연동")
        for name, stage in UPCOMING_TABS:
            placeholder = QLabel(f"{name.split(' ', 1)[1]} 기능은 {stage}단계에서 추가될 예정이에요.")
            placeholder.setAlignment(Qt.AlignCenter)
            idx = self.tabs.addTab(placeholder, name)
            self.tabs.setTabEnabled(idx, False)
        self.setCentralWidget(self.tabs)
        self._build_menu()
        self._build_status_bar()

    # ------------------------------------------------------------------ 메뉴
    def _build_menu(self) -> None:
        from .theme import THEMES
        view = self.menuBar().addMenu("보기")
        theme_menu = view.addMenu("테마")
        group = QActionGroup(self)
        for mode, label in THEMES:
            a = QAction(label, self, checkable=True)
            a.setChecked(self.settings.theme == mode)
            a.triggered.connect(lambda _=False, m=mode: self.set_theme(m))
            group.addAction(a)
            theme_menu.addAction(a)
        help_menu = self.menuBar().addMenu("도움말")
        wiz = help_menu.addAction("시작 마법사…")
        wiz.triggered.connect(self.show_wizard)
        logs = help_menu.addAction("기록(로그) 폴더 열기")
        logs.triggered.connect(self._open_logs)
        help_menu.addSeparator()
        news = help_menu.addAction("✨ 추가된 기능…")
        news.setMenuRole(QAction.NoRole)
        news.triggered.connect(lambda: self._about(1))
        about = help_menu.addAction("앱 소개…")
        about.setMenuRole(QAction.NoRole)  # macOS에서도 '도움말' 메뉴에 그대로 둔다
        about.triggered.connect(lambda: self._about(0))

    def set_theme(self, mode: str) -> None:
        from .theme import apply_theme
        self.settings.theme = mode
        self.save_settings()
        apply_theme(QApplication.instance(), mode)
        self._restyle_if_needed()

    # ---- 화면 모드가 바뀌면 스타일 다시 적용
    @staticmethod
    def _current_palette_key() -> tuple:
        pal = QApplication.palette()
        return tuple(pal.color(r).rgba() for r in (QPalette.Window, QPalette.WindowText, QPalette.Base,
                                                    QPalette.Text, QPalette.PlaceholderText, QPalette.Mid))

    def _restyle_if_needed(self) -> None:
        key = self._current_palette_key()
        if key == self._palette_key:
            return
        self._palette_key = key
        self.setStyleSheet("")
        self.setStyleSheet(STYLE)
        self.chat._render()

    def changeEvent(self, event) -> None:
        if event.type() in (QEvent.ApplicationPaletteChange, QEvent.PaletteChange, QEvent.ThemeChange):
            self._restyle_timer.start()
        super().changeEvent(event)

    def show_wizard(self) -> None:
        from .wizard import SetupWizard
        SetupWizard(self).exec()

    def _open_logs(self) -> None:
        from ..core.settings import logs_dir
        d = logs_dir()
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def _about(self, tab: int = 0) -> None:
        from .about import AboutDialog
        AboutDialog(self, tab).exec()

    def _build_status_bar(self) -> None:
        """창 아래쪽 오른편에 버전을 늘 표시한다. 새 버전으로 처음 켜면 추가된 기능을 알려준다."""
        from .. import __version__
        from .about import changes_since
        self.version_lbl = QLabel(f"라마런처 v{__version__}")
        self.version_lbl.setObjectName("versionBadge")
        # 눈에 잘 띄게: 진한 글씨 + 테두리 (밝은·어두운 테마 모두 palette 색을 따름)
        self.version_lbl.setStyleSheet("QLabel#versionBadge { font-weight: 600; padding: 2px 10px; margin: 2px 6px;"
                                       " border: 1px solid palette(mid); border-radius: 9px; }")
        self.version_lbl.setToolTip("눌러서 추가된 기능 보기")
        self.version_lbl.setCursor(Qt.PointingHandCursor)
        self.version_lbl.mousePressEvent = lambda _e: self._about(1)
        self.statusBar().addPermanentWidget(self.version_lbl)
        seen = self.settings.last_seen_version
        if seen != __version__:
            # 1.0.1 이하는 이 값을 저장하지 않았으므로, 이미 써 온 사용자면 1.0.1에서 올라온 것으로 본다
            prev = seen or ("1.0.1" if self.settings.first_run_done else "")
            if prev and changes_since(prev):
                self.statusBar().showMessage(f"✨ v{__version__}로 업데이트됐어요. 오른쪽 아래 버전을 누르면 추가된 기능을 볼 수 있어요.",
                                             15000)
            self.settings.last_seen_version = __version__
            self.save_settings()

    def save_settings(self) -> None:
        try:
            self.settings.save()
        except OSError as e:
            self.statusBar().showMessage(f"설정을 저장하지 못했어요: {e}", 5000)

    def _on_server_state(self, state: ServerState) -> None:
        mark = {ServerState.RUNNING: " 🟢", ServerState.STARTING: " 🟡", ServerState.ERROR: " 🔴"}.get(state, "")
        self.tabs.setTabText(self.server_index, "▶️ 서버" + mark)
        self.chat.set_server(state, self.server.controller.base_url, self.server.running)
        self._update_compat_proxy(state)
        if hasattr(self, "integrations"):
            self.integrations.refresh()

    def _on_download_requested(self, model: HFModel, quant: QuantFile, mmproj) -> None:
        system = self.dashboard.system
        if system:
            fit = assess_fit(system, ModelSpec(file_size=quant.size, n_ctx_train=model.context_length), 4096)
            if fit.fit == Fit.INSUFFICIENT and QMessageBox.warning(
                    self, "이 컴퓨터에서는 실행하기 어려워요",
                    f"{model.name} {quant.quant} ({format_bytes(quant.size)})\n\n{fit.reason}\n\n그래도 받을까요?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        if model.is_embedding:
            QMessageBox.information(self, "임베딩 모델", "이 모델은 문서 검색(RAG)용 임베딩 모델이라 대화에는 쓸 수 없어요.")
        if self.downloads.enqueue(model, quant, mmproj, run_after=self.browse.run_after_cb.isChecked()):
            self.statusBar().showMessage(f"⬇️ {model.name} {quant.quant} 다운로드를 시작했어요. [다운로드] 탭에서 진행 상황을 볼 수 있어요.", 6000)

    def _on_downloads_count(self, n: int) -> None:
        self.tabs.setTabText(self.downloads_index, "⬇️ 다운로드" + (f" ({n})" if n else ""))

    # ------------------------------------------------------------------ 런처 연동
    def _on_launcher_statuses(self, statuses: dict) -> None:
        import sys as _sys
        from ..core.launchers import by_id
        opts = [("gguf", "GGUF — llama.cpp·Ollama·LM Studio 등")]
        apple = _sys.platform == "darwin" and (self.dashboard.system is None or self.dashboard.system.arch == "arm64")
        if apple:
            opts.append(("mlx", "MLX — MLX-LM·oMLX·LM Studio (Apple Silicon)"))
            if by_id("uzu").availability(self.dashboard.system)[0]:
                opts.append(("uzu", "uzu (Mirai) — Apple Silicon 고속 엔진"))
        if by_id("vllm").availability(self.dashboard.system)[0] or getattr(statuses.get("vllm"), "installed", False):
            opts.append(("safetensors", "safetensors — vLLM (Linux+NVIDIA)"))
        self.browse.set_format_options(opts)
        self.browse.ollama_available = bool(getattr(statuses.get("ollama"), "installed", False))
        self.browse.uzu_available = bool(getattr(statuses.get("uzu"), "installed", False))
        self._refresh_uzu_catalog(statuses.get("uzu"))
        self.browse._update_download_btn()
        st = statuses.get(self.server.launcher.id)
        cur = self.server.launcher_status
        if st is not None and (cur is None or cur.installed != st.installed or cur.path != st.path):
            self.server.detect_launcher()
        self.models.refresh_later()

    # ------------------------------------------------------------------ 개발 도구 연동
    def _compat_port(self, server_port: int) -> int:
        return server_port + self.settings.compat_proxy_offset if server_port + self.settings.compat_proxy_offset < 65536 \
            else server_port - self.settings.compat_proxy_offset

    def _update_compat_proxy(self, state: ServerState) -> None:
        """서버가 켜지면 Claude Code 호환 주소(서버 포트 + 1000)를 함께 연다."""
        from ..core.compat_proxy import CompatProxy
        proxy = getattr(self, "compat_proxy", None)
        if state == ServerState.RUNNING:
            ctl = self.server.controller
            if proxy and proxy.upstream == ctl.base_url:
                return
            if proxy:
                proxy.stop()
            port = self._compat_port(ctl.port)
            try:
                self.compat_proxy = CompatProxy(ctl.base_url, ctl.host, port)
                self.compat_proxy.start()
            except OSError as e:
                self.compat_proxy = None
                self.statusBar().showMessage(f"Claude Code 호환 주소(포트 {port})를 열지 못했어요: {e}", 8000)
        elif state in (ServerState.STOPPED, ServerState.ERROR) and proxy:
            proxy.stop()
            self.compat_proxy = None

    def _integration_context(self):
        from ..core.integrations import Context
        from ..core.netutil import client_host
        srv = self.server
        o = srv.current_options()
        running = srv.controller.state == ServerState.RUNNING
        info = srv.running if running else {}
        mi = srv.model_info
        tools = info.get("tools") if running else (mi.supports_tools if mi else None)
        if running and not tools and info.get("engine") not in (None, "llamacpp", "koboldcpp"):
            tools = None  # Ollama/MLX 등은 GGUF 템플릿으로 판단할 수 없음
        if not mi and not running:
            tools = None
        return Context(
            base_url=srv.controller.base_url if running else f"http://{client_host(o.host)}:{o.port}",
            model=info.get("alias") or o.alias or "local-model", api_key=info.get("api_key", o.api_key) if running else o.api_key,
            context=info.get("ctx_size", o.ctx_size), running=running,
            engine_id=info.get("engine", srv.launcher.id), engine_name=info.get("engine_name", srv.launcher.name),
            model_name=info.get("model_name") or (srv.name_for(str(mi.path)) if mi else ""),
            supports_tools=tools, vision=bool(info.get("vision", bool(o.mmproj))), jinja=o.jinja, host=o.host,
            total_ram=self.dashboard.system.total_ram if self.dashboard.system else 0,
            anthropic_base_url=f"http://{client_host(o.host if not running else srv.controller.host)}:"
                               f"{self._compat_port(srv.controller.port if running else o.port)}")

    def _start_server_for_tool(self) -> bool:
        """연동 탭 [서버 켜고 실행]: 서버 탭 설정 그대로 켠다."""
        if not self.server.controller.is_active:
            self.server.start_server()
        return self.server.controller.is_active

    def _agent_preset(self) -> None:
        from ..core.recommender import Preset
        srv = self.server
        srv.preset_combo.setCurrentIndex(srv.preset_combo.findData(Preset.AGENT.value))
        srv.auto_configure(show_notes=True)
        self.tabs.setCurrentIndex(self.server_index)
        if srv.controller.is_active:
            self.statusBar().showMessage("설정을 바꿨어요. [재시작]을 눌러야 서버에 반영돼요.", 8000)

    def _find_category(self, cat_id: str) -> None:
        self.browse.select_category(cat_id)
        self.tabs.setCurrentIndex(self.tabs.indexOf(self.browse))

    def _use_engine(self, launcher_id: str) -> None:
        self.server.set_engine(launcher_id)
        self.tabs.setCurrentIndex(self.server_index)

    def _update_engine(self, launcher_id: str) -> None:
        """모델이 엔진보다 새로워서 실행이 안 될 때: 런처 탭에서 엔진을 업데이트한다."""
        from ..core.launchers import by_id
        launcher = by_id(launcher_id)
        st = self.launchers.statuses.get(launcher_id)
        plans = launcher.update_plans(self.launchers.system, st) if st and st.installed else []
        self.tabs.setCurrentIndex(self.launchers_index)
        if not plans:
            QMessageBox.information(self, f"{launcher.name} 업데이트",
                                    f"{launcher.name}을(를) 자동으로 업데이트할 수 없는 설치예요. "
                                    "[런처] 탭에서 다시 설치하거나 직접 최신 버전으로 올려 주세요.")
            return
        # 막 나온 모델은 Homebrew판보다 GitHub 최신 빌드가 먼저 지원한다 (Muse-Glimmer 1.5 비전 등)
        plan = next((p for p in plans if "GitHub 최신" in p.label), plans[0])
        self.launchers.run_plan(launcher, plan, "업데이트")

    def _find_models_for(self, fmt: str) -> None:
        self.browse.set_format("gguf" if fmt == "ollama" else fmt)
        self.tabs.setCurrentIndex(self.tabs.indexOf(self.browse))

    def _ollama_pull(self, repo: str, quant: str) -> None:
        from ..core.launchers import by_id
        from ..core.launchers.base import CommandStep, InstallPlan
        st = self.launchers.statuses.get("ollama")
        if not (st and st.installed and st.path):
            QMessageBox.information(self, "Ollama 없음", "Ollama가 설치되어 있지 않아요. [런처] 탭에서 설치해 주세요.")
            return
        ref = f"hf.co/{repo}:{quant}"
        plan = InstallPlan(f"Ollama로 받기: {ref}", [CommandStep([str(st.path), "pull", ref], f"ollama pull {ref}")],
                           note="Ollama 앱(또는 ollama serve)이 켜져 있어야 해요. 받은 모델은 Ollama의 저장소에 들어가요.")
        self.tabs.setCurrentIndex(self.launchers_index)
        self.launchers.run_plan(by_id("ollama"), plan, "받기")

    def _refresh_uzu_catalog(self, st) -> None:
        """설치된 uzu가 받을 수 있는 모델 목록을 읽어 모델 찾기에 알려 준다 (버전이 바뀔 때만)."""
        key = (str(getattr(st, "path", "")), getattr(st, "version", ""))
        if not (st and st.installed) or key == getattr(self, "_uzu_catalog_key", None):
            return
        self._uzu_catalog_key = key
        from ..core.launchers import by_id
        from .workers import run_in_background
        launcher = by_id("uzu")
        run_in_background(lambda: launcher.catalog(st),
                          lambda cat: self.browse.set_uzu_catalog(cat, st.version), lambda e: None)

    def _uzu_pull(self, repo: str) -> None:
        from ..core.launchers import by_id
        st = self.launchers.statuses.get("uzu")
        if not (st and st.installed and st.path):
            QMessageBox.information(self, "uzu 없음", "uzu(mirai)가 설치되어 있지 않아요. [런처] 탭에서 먼저 설치해 주세요.")
            self.tabs.setCurrentIndex(self.launchers_index)
            return
        launcher = by_id("uzu")
        self.tabs.setCurrentIndex(self.launchers_index)
        self.launchers.run_plan(launcher, launcher.pull_plan(st, repo), "받기")

    def _on_download_files_deleted(self, paths: list) -> None:
        for p in paths:
            self.models._forget_paths(p)
        self.save_settings()
        self.models.refresh_later()
        self.statusBar().showMessage(f"🗑 모델 {len(paths)}개를 지웠어요.", 5000)

    # ---- 실행 오류 → 다시 받기
    def redownload_source(self, path: str) -> Optional[dict]:
        """이 모델 파일을 어디서 받았는지: {repo, fmt, names, quant, mmproj, inside}. 모르면 None."""
        from ..core.downloader import read_manifest
        mdir = Path(self.settings.models_dir)
        e = next((x for x in read_manifest(mdir) if x.get("path") == path), None) or {}
        m = next((x for x in self.models.models if str(x.path) == path), None)
        repo = e.get("repo") or (m.repo if m else "")
        if not repo or (m and m.source in ("ollama", "hfcache", "mirai", "strata")):
            return None
        fmt = e.get("format") or (m.fmt if m else "gguf")
        names = {Path(n).name for n in (e.get("files") or [])} or {Path(path).name}
        try:
            inside = Path(path).resolve().is_relative_to(mdir.resolve())
        except OSError:
            inside = False
        return {"repo": repo, "fmt": fmt, "names": names, "quant": e.get("quant") or (m.quant if m else ""),
                "mmproj": Path(e["mmproj"]).name if e.get("mmproj") else "", "inside": inside}

    def _redownload(self, path: str) -> None:
        src = self.redownload_source(path)
        name = Path(path).name
        if not src:
            if QMessageBox.question(
                    self, "모델 파일에 문제가 있어요",
                    f"{name}\n\n모델 파일이 손상됐거나 덜 받아진 것 같아요. 어디서 받은 파일인지 알 수 없어서 자동으로 다시 받을 수는 "
                    "없어요.\n[모델 찾기]에서 같은 모델을 찾아 다시 받을까요?") == QMessageBox.Yes:
                self.tabs.setCurrentWidget(self.browse)
                self.browse.repo_edit.setFocus()
            return
        note = "기존 파일을 지우고 " if src["inside"] else "원래 파일은 그대로 두고 라마런처 모델 폴더에 "
        if QMessageBox.question(
                self, "모델을 다시 받을까요?",
                f"{name}\n\n모델 파일이 손상됐거나 덜 받아진 것 같아요 (실행 중 파일 읽기 오류).\n"
                f"{note}허깅페이스({src['repo']})에서 같은 파일을 다시 받고, 다 받으면 바로 실행할까요?") != QMessageBox.Yes:
            return
        if self.server.controller.is_active:
            self.server.controller.stop_blocking(5000)
        self.statusBar().showMessage(f"{src['repo']} 파일 목록을 확인하는 중…", 5000)
        from .workers import run_in_background
        repo, fmt = src["repo"], src["fmt"]
        run_in_background(lambda: self.hf.list_files(repo, use_cache=False, fmt=fmt),
                          lambda files: self._redownload_files(path, src, files),
                          lambda e: QMessageBox.warning(self, "다시 받을 수 없어요", f"허깅페이스에서 파일 목록을 가져오지 못했어요.\n{e}"))

    def _redownload_files(self, path: str, src: dict, files) -> None:
        target = next((q for q in files.quants if {Path(p).name for p in q.paths} & src["names"]), None) or \
            next((q for q in files.quants if src["quant"] and q.quant == src["quant"]), None)
        if not target:
            QMessageBox.warning(self, "다시 받을 수 없어요",
                                f"{src['repo']} 저장소에서 같은 파일을 찾지 못했어요. 저장소가 바뀌었을 수 있어요. [모델 찾기]에서 다시 골라 주세요.")
            return
        mm = next((q for q in files.mmproj if src["mmproj"] and Path(q.paths[0]).name == src["mmproj"]), None)
        if src["inside"]:
            base = Path(path) if Path(path).is_dir() else Path(path).parent
            for q in [target] + ([mm] if mm else []):
                for p in q.paths:
                    f = base / (p if q.kind != "gguf" else Path(p).name)
                    try:
                        f.unlink(missing_ok=True)
                    except OSError:
                        pass
        # 예전에 끝난 같은 받기 항목이 남아 있으면 새로 받지 않으므로 목록에서 뺀다
        mgr = self.downloads.manager
        for it in list(mgr.items.values()):
            if it.repo == src["repo"] and it.quant == target.quant and not it.status.active:
                mgr.remove(it.id)
                self.downloads._remove_row(it.id)
        if self.downloads.enqueue(HFModel(id=src["repo"]), target, mm, run_after=True):
            self.tabs.setCurrentIndex(self.downloads_index)
            self.statusBar().showMessage(f"⬇️ {target.filename} 을(를) 다시 받는 중이에요. 다 받으면 바로 실행해요.", 8000)

    def _local_path_for(self, repo: str, q) -> Optional[str]:
        """모델 찾기에서 고른 파일을 이미 받아 두었으면 그 경로."""
        first = Path(q.paths[0]).name if q.paths else ""
        for m in self.models.models:
            if not m.path.exists() or m.error:
                continue
            if q.kind == "gguf":
                if m.fmt == "gguf" and m.path.name == first and (not m.repo or m.repo == repo):
                    return str(m.path)
            elif m.is_dir and m.repo == repo and m.fmt == q.kind:
                return str(m.path)
        return None

    def _run_and_start(self, path: str) -> None:
        """모델을 서버 탭에 고르고 서버까지 켠다 (엔진 확인이 끝날 때까지 잠깐 기다림)."""
        self._run_model(path)
        srv = self.server
        if srv.model_path != str(Path(path)) or srv.controller.is_active:
            return
        tries = {"n": 0}

        def attempt():
            if srv.controller.is_active or srv.model_path != str(Path(path)):
                return
            st = srv.launcher_status
            if st is None and tries["n"] < 40:
                tries["n"] += 1
                QTimer.singleShot(250, attempt)
                return
            if st and st.installed:
                srv.start_server()
            else:
                self.statusBar().showMessage(f"{srv.launcher.name}이(가) 설치되어 있지 않아 서버를 켜지 못했어요. [런처] 탭에서 설치해 주세요.", 8000)
        QTimer.singleShot(0, attempt)

    def _run_model(self, path: str, mmproj=None) -> None:
        if self.server.controller.is_active and self.server.running.get("model_path") != path:
            if QMessageBox.question(self, "다른 모델이 실행 중이에요",
                                    "지금 실행 중인 서버를 멈추고 이 모델로 바꿀까요?\n"
                                    "(바꾼 뒤 [서버] 탭에서 ▶ 서버 시작을 눌러 주세요)") != QMessageBox.Yes:
                return
            self.server.controller.stop()
        # 모델 형식에 맞는 엔진으로 바꾼다
        from ..core.launchers import by_id
        from ..core.model_library import dir_format, is_strata_config
        if is_strata_config(Path(path)):
            ok, why = by_id("strata").availability(self.dashboard.system)
            if not ok:
                QMessageBox.information(self, "이 컴퓨터에서 실행할 수 없어요", f"Strata: {why}")
                return
            if self.server.launcher.id != "strata":
                self.server.set_engine("strata")
        elif Path(path).is_dir():
            fmt = dir_format(Path(path))
            want = {"mlx": "mlx", "uzu": "uzu"}.get(fmt, "vllm")
            if fmt in self.server.launcher.formats:   # 지금 엔진이 이 형식을 받으면 그대로 (예: MLX를 oMLX로)
                want = self.server.launcher.id
            ok, why = by_id(want).availability(self.dashboard.system)
            if not ok:
                QMessageBox.information(self, "이 컴퓨터에서 실행할 수 없는 형식이에요", f"{by_id(want).name}: {why}")
                return
            if self.server.launcher.id != want:
                self.server.set_engine(want)
        elif self.server.launcher.model_is_dir or self.server.launcher.model_is_config:
            self.server.set_engine("llamacpp")
        self.server.select_model_path(path, mmproj)
        self.tabs.setCurrentIndex(self.server_index)

    def closeEvent(self, event):
        busy = []
        if self.server.controller.is_active:
            busy.append("AI 서버가 실행 중이에요 (종료하면 꺼져요).")
        if self.downloads.has_active():
            busy.append("다운로드 중인 모델이 있어요 (다음에 이어받을 수 있어요).")
        if busy:
            answer = QMessageBox.question(self, "종료", "\n".join(busy) + "\n\n종료할까요?")
            if answer != QMessageBox.Yes:
                event.ignore()
                return
        self.chat.shutdown()
        self.launchers.shutdown()
        self.integrations.shutdown()
        if getattr(self, "compat_proxy", None):
            self.compat_proxy.stop()
        self.downloads.shutdown()
        self.server.shutdown()
        self.save_settings()
        event.accept()
