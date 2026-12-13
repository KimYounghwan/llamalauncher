"""앱 설정 저장/불러오기 (OS별 사용자 설정 폴더의 JSON 파일)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from platformdirs import user_config_dir

APP_NAME = "LlamaLauncher"


def config_dir() -> Path:
    return Path(user_config_dir(APP_NAME, appauthor=False))


def logs_dir() -> Path:
    return config_dir() / "logs"


def default_models_dir() -> Path:
    return Path.home() / APP_NAME / "models"


@dataclass
class Settings:
    models_dir: str = field(default_factory=lambda: str(default_models_dir()))
    theme: str = "system"  # system | light | dark
    first_run_done: bool = False
    last_seen_version: str = ""   # 새 버전으로 처음 켰을 때 추가 기능 안내용
    launcher_paths: dict[str, str] = field(default_factory=dict)
    recent_models: list[str] = field(default_factory=list)
    last_model: str = ""
    server_options: dict = field(default_factory=dict)  # 마지막으로 쓴 ServerOptions
    server_preset: str = "balanced"
    user_presets: dict[str, dict] = field(default_factory=dict)
    hf_hide_risky: bool = True
    hf_trusted_only: bool = False
    max_downloads: int = 2
    server_engine: str = "llamacpp"
    hf_format: str = "gguf"           # 모델 찾기에서 검색할 형식
    hf_translate: bool = True         # 모델 설명을 한국어로 번역해서 보여 주기
    hf_run_after: bool = True         # [받기] 후 다 받으면 바로 서버 실행
    compat_proxy_offset: int = 1000   # Claude Code 호환 주소 = 서버 포트 + 이 값   # 서버 탭에서 쓰는 실행 엔진 (런처 id)
    # 내 모델
    added_models: list[str] = field(default_factory=list)     # [파일 직접 선택]으로 추가한 파일
    model_folders: list[str] = field(default_factory=list)    # 스캔해서 가져온 폴더
    model_names: dict[str, str] = field(default_factory=dict)  # 경로 → 사용자가 바꾼 표시 이름
    launch_dirs: dict[str, str] = field(default_factory=dict)  # 연동 탭 바로 실행: 도구 id → 마지막 작업 폴더
    show_external_models: bool = True                          # LM Studio·Ollama 모델도 보기
    drive_folder: str = ""   # 구글 드라이브 저장 폴더 (비우면 드라이브 앱 폴더 안 'LlamaLauncher 모델')
    # 채팅 테스트
    chat_system_prompt: str = "당신은 친절한 도우미입니다. 한국어로 간결하게 답하세요."
    chat_show_reasoning: bool = True

    MAX_RECENT = 15

    def add_recent_model(self, path: str) -> None:
        self.recent_models = [path] + [p for p in self.recent_models if p != path]
        del self.recent_models[self.MAX_RECENT:]
        self.last_model = path

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or config_dir() / "settings.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save(self, path: Path | None = None) -> None:
        path = path or config_dir() / "settings.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
