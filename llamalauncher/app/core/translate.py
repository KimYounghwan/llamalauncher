"""모델 설명(허깅페이스 모델 카드 요약)을 한국어로 바꾼다.

공개된 모델 카드 글만 보낸다 (사용자 정보·파일은 보내지 않음). 키가 필요 없는 구글 번역 웹 주소를 쓰고,
결과는 캐시에 저장한다. 실패하면 빈 문자열을 돌려주고 화면에는 원문을 그대로 보여 준다.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional

import requests

GOOGLE = "https://translate.googleapis.com/translate_a/single"
MAX_CHARS = 4500
_HANGUL = re.compile(r"[가-힣]")
_LETTER = re.compile(r"[A-Za-z가-힣]")


def is_mostly_korean(text: str) -> bool:
    letters = _LETTER.findall(text or "")
    return bool(letters) and len(_HANGUL.findall(text)) / len(letters) > 0.5


def _chunks(text: str, size: int = 1800) -> list[str]:
    """문단 단위로 잘라 한 번에 너무 길게 보내지 않는다."""
    out, cur = [], ""
    for para in text.split("\n"):
        if len(cur) + len(para) + 1 > size and cur:
            out.append(cur)
            cur = ""
        cur += para + "\n"
    if cur.strip():
        out.append(cur)
    return out


def parse_google(data) -> str:
    try:
        return "".join(seg[0] for seg in data[0] if seg and seg[0])
    except (TypeError, IndexError, KeyError):
        return ""


def translate_ko(text: str, session: Optional[requests.Session] = None, cache_dir: Optional[Path] = None,
                 timeout: float = 15) -> str:
    """한국어 번역. 이미 한국어이면 그대로, 실패하면 ""."""
    text = (text or "").strip()[:MAX_CHARS]
    if not text:
        return ""
    if is_mostly_korean(text):
        return text
    cp = None
    if cache_dir:
        cp = Path(cache_dir) / ("ko-" + hashlib.sha1(text.encode("utf-8")).hexdigest() + ".txt")
        try:
            return cp.read_text(encoding="utf-8")
        except OSError:
            pass
    s = session or requests.Session()
    parts = []
    for chunk in _chunks(text):
        try:
            r = s.get(GOOGLE, params={"client": "gtx", "sl": "auto", "tl": "ko", "dt": "t", "q": chunk},
                      timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                return ""
            parts.append(parse_google(r.json()))
        except (requests.RequestException, ValueError):
            return ""
    out = "".join(parts).strip()
    if out and cp:
        try:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(out, encoding="utf-8")
        except OSError:
            pass
    return out
