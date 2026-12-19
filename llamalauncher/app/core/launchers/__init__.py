"""런처 목록."""

from __future__ import annotations

from .base import Launcher, LauncherStatus
from .llamacpp import LlamaCppLauncher
from .ollama import OllamaLauncher
from .uzu import UzuLauncher
from .omlx import OmlxLauncher
from .strata import StrataLauncher
from .others import (
    JanLauncher, KoboldCppLauncher, LMStudioLauncher, MlxLauncher, TextGenWebUILauncher, UnslothLauncher, VllmLauncher,
)

FORMAT_LABELS = {
    "gguf": "GGUF",
    "mlx": "MLX (Apple Silicon)",
    "uzu": "uzu (Mirai, Apple Silicon)",
    "strata": "Strata 실행 설정",
    "safetensors": "safetensors (vLLM)",
    "ollama": "Ollama 라이브러리",
}


def all_launchers() -> list[Launcher]:
    return [LlamaCppLauncher(), OllamaLauncher(), LMStudioLauncher(), KoboldCppLauncher(), MlxLauncher(),
            OmlxLauncher(), UzuLauncher(), StrataLauncher(), VllmLauncher(), JanLauncher(), UnslothLauncher(),
            TextGenWebUILauncher()]


def by_id(launcher_id: str) -> Launcher:
    for l in all_launchers():
        if l.id == launcher_id:
            return l
    raise KeyError(launcher_id)


__all__ = ["Launcher", "LauncherStatus", "all_launchers", "by_id", "FORMAT_LABELS"]
