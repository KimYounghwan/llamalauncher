"""llama-server 로그 해석: 줄 분류, 속도(tokens/s) 추출, 오류를 쉬운 말로 설명."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_TPS_RE = re.compile(r"(prompt eval|eval) time\s*=.*?([\d.]+)\s*tokens per second", re.I)


@dataclass
class SpeedSample:
    kind: str  # "prompt" | "generate"
    tokens_per_sec: float


def classify(line: str) -> str:
    """'error' | 'warn' | 'ok' | 'info'"""
    low = line.lower()
    if any(k in low for k in ("error", "failed", "out of memory", "exception", "abort")):
        return "error"
    if "warn" in low:
        return "warn"
    if "server is listening" in low or "model loaded" in low or "all slots are idle" in low:
        return "ok"
    return "info"


def parse_speed(line: str) -> Optional[SpeedSample]:
    m = _TPS_RE.search(line)
    if not m:
        return None
    kind = "prompt" if m.group(1).lower().startswith("prompt") else "generate"
    try:
        return SpeedSample(kind, float(m.group(2)))
    except ValueError:
        return None


# 모델이 엔진보다 새로워서 생기는 오류 (파일은 멀쩡하고, 엔진을 업데이트하면 고쳐짐)
_ENGINE_TOO_OLD = ("unknown model architecture", "unknown architecture", "unknown pre-tokenizer",
                   "unknown tokenizer", "unsupported tokenizer", "unknown vocab type", "unknown projector type",
                   "unsupported projector", "unknown ggml type", "invalid ggml type", "unsupported model architecture")
_UNKNOWN_NAME_RE = re.compile(r"unknown (?:model architecture|pre-tokenizer type|projector type|tokenizer[^:]*):\s*'([^']+)'",
                              re.I)

_HINTS: list[tuple[tuple[str, ...], str]] = [
    (("out of memory", "failed to allocate", "unable to allocate", "cudamalloc failed",
      "insufficient memory", "failed to create context", "kiogpucommandbuffercallbackerroroutofmemory"),
     "메모리가 부족해요. 문맥 길이를 줄이거나, GPU 레이어 수를 낮추거나, 더 작은 양자화(Q4_K_M 등) 모델을 선택해 보세요. "
     "[🪄 자동 설정]을 누르면 안전한 값으로 맞춰 드려요."),
    (("couldn't bind", "address already in use", "failed to bind", "bind failed"),
     "포트가 이미 사용 중이에요. 다른 프로그램(또는 이미 실행 중인 서버)이 같은 포트를 쓰고 있어요. 포트 번호를 바꿔 보세요."),
    (_ENGINE_TOO_OLD,
     "모델 파일은 멀쩡해요. 설치된 llama.cpp가 이 모델 종류를 아직 몰라요 (새로 나온 모델이에요). "
     "[🔄 llama.cpp 업데이트]를 눌러 최신 버전으로 올린 뒤 다시 시작해 보세요. 다시 받을 필요는 없어요. "
     "Homebrew판이 아직 최신이 아니면 'GitHub 최신 빌드'를 고르세요. 이미지 이해 파일(mmproj)만 모르는 경우에는 "
     "[🖼️ 이미지 기능 없이 시작]으로 글자 대화는 바로 쓸 수 있어요."),
    (("failed to load model", "error loading model", "invalid magic", "gguf_init_from_file", "tensor data is not within"),
     "모델 파일을 열 수 없어요. 다운로드가 덜 됐거나 손상된 파일일 수 있어요. 다시 받아 보세요."),
    (("invalid argument", "unknown argument", "error: invalid", "unrecognized option"),
     "설치된 llama.cpp 버전이 지원하지 않는 옵션이 있어요. 고급 옵션의 직접 입력 인자를 확인하거나 llama.cpp를 업데이트해 보세요."),
    (("no such file", "cannot open", "permission denied"),
     "파일을 찾을 수 없거나 열 권한이 없어요. 모델 파일 경로를 확인해 주세요."),
]


# 모델 파일이 덜 받아졌거나 손상됐을 때 엔진이 내는 말 (다시 받으면 고쳐지는 오류)
_FILE_BROKEN = ("invalid magic", "gguf_init_from_file", "tensor data is not within", "failed to read",
                "unexpectedly reached end of file", "unexpected end of file", "file is truncated", "corrupt",
                "failed to load model", "error loading model", "safetensors_rust.safetensorerror",
                "header too large", "incomplete metadata", "invalid header")
# 파일은 멀쩡하고 엔진·설정 문제인 경우 (다시 받아도 소용없음)
_NOT_FILE = _ENGINE_TOO_OLD + ("out of memory", "failed to allocate",
             "unable to allocate", "insufficient memory", "address already in use", "couldn't bind")


def is_model_file_error(lines: list[str]) -> bool:
    """최근 로그로 보아 모델 파일을 다시 받으면 고쳐질 오류인지."""
    text = "\n".join(lines).lower()
    return any(k in text for k in _FILE_BROKEN) and not any(k in text for k in _NOT_FILE)


def is_engine_too_old(lines: list[str]) -> bool:
    """모델이 설치된 엔진보다 새로워서 못 여는 경우인지 (엔진 업데이트가 답)."""
    text = "\n".join(lines).lower()
    return any(k in text for k in _ENGINE_TOO_OLD)


def is_projector_unknown(lines: list[str]) -> bool:
    """본 모델은 읽혔고 이미지 이해 파일(mmproj)의 형식만 엔진이 모르는 경우인지."""
    text = "\n".join(lines).lower()
    return ("unknown projector type" in text or "unsupported projector" in text) and not any(
        k in text for k in ("unknown model architecture", "unknown pre-tokenizer", "unknown architecture"))


def unknown_model_kind(lines: list[str]) -> str:
    """엔진이 모른다고 한 모델 종류 이름 (예: qwen4). 없으면 빈 문자열."""
    for line in reversed(lines):
        m = _UNKNOWN_NAME_RE.search(line)
        if m:
            return m.group(1)
    return ""


def explain_error(lines: list[str]) -> Optional[str]:
    """최근 로그에서 원인을 찾아 해결 방법을 돌려준다."""
    text = "\n".join(lines).lower()
    for keys, hint in _HINTS:
        if any(k in text for k in keys):
            return hint
    return None
