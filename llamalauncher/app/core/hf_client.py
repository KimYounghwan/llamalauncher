"""허깅페이스 모델 검색, 파일 목록 분석, 캐시.

공개 REST API만 사용한다 (https://huggingface.co/docs/hub/api).
네트워크 함수는 모두 동기식이므로 UI에서는 백그라운드 스레드로 호출한다.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests

from .hardware import SystemInfo
from .recommender import Fit, ModelSpec, assess_fit
from .settings import config_dir

HF = "https://huggingface.co"
CACHE_TTL = 6 * 3600
USER_AGENT = "LlamaLauncher/0.3"
CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"

# 형식(런처)별 검색 필터 — 5단계에서 런처가 늘어나면 여기에 추가
FORMAT_FILTERS = {"gguf": "gguf", "mlx": "mlx", "safetensors": "safetensors"}
UZU_AUTHOR = "trymirai"   # uzu(Mirai) 형식 모델은 이 제작자 저장소에만 있다


class HFError(Exception):
    """사용자에게 그대로 보여줄 수 있는 쉬운 오류 메시지."""


# ---------------------------------------------------------------- 카탈로그
@dataclass
class Category:
    id: str
    icon: str
    name: str
    description: str
    queries: list[dict]
    trusted_only: bool = False
    fit_only: bool = False
    require_text: bool = False
    max_params_b: Optional[float] = None
    boost_keywords: list[str] = field(default_factory=list)

    def matches_keywords(self, model_id: str) -> bool:
        low = model_id.lower()
        return any(k in low for k in self.boost_keywords)

    @property
    def label(self) -> str:
        return f"{self.icon}  {self.name}"


@dataclass
class Catalog:
    categories: list[Category]
    trusted_authors: set[str]
    hidden_keywords: list[str]
    text_pipelines: set[str]

    @classmethod
    def load(cls, path: Path = CATALOG_PATH) -> "Catalog":
        data = json.loads(path.read_text(encoding="utf-8"))
        names = Category.__dataclass_fields__
        cats = [Category(**{k: v for k, v in c.items() if k in names}) for c in data["categories"]]
        return cls(cats, {a.lower() for a in data.get("trusted_authors", [])},
                   [k.lower() for k in data.get("hidden_keywords", [])], set(data.get("text_pipelines", [])))

    def get(self, cat_id: str) -> Category:
        return next(c for c in self.categories if c.id == cat_id)

    def is_trusted(self, author: str) -> bool:
        return author.lower() in self.trusted_authors

    def is_hidden(self, model_id: str) -> bool:
        low = model_id.lower()
        return any(k in low for k in self.hidden_keywords)


# ---------------------------------------------------------------- 모델 정보
_PARAMS_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")


def params_from_name(name: str) -> Optional[float]:
    """이름에서 파라미터 수(B) 추정: 'Qwen3-30B-A3B' → 30 (MoE는 전체 크기)."""
    nums = [float(m.group(1)) for m in _PARAMS_RE.finditer(name)]
    return max(nums) if nums else None


@dataclass
class HFModel:
    id: str
    downloads: int = 0
    likes: int = 0
    last_modified: str = ""
    pipeline: str = ""
    tags: list[str] = field(default_factory=list)
    params: Optional[int] = None          # 전체 파라미터 수
    context_length: Optional[int] = None
    architecture: str = ""
    supports_tools: bool = False
    gated: bool = False
    license: str = ""
    base_model: str = ""

    @property
    def author(self) -> str:
        return self.id.split("/", 1)[0]

    @property
    def name(self) -> str:
        return self.id.split("/", 1)[-1]

    @property
    def params_b(self) -> Optional[float]:
        if self.params:
            return self.params / 1e9
        return params_from_name(self.name)

    @property
    def is_vision(self) -> bool:
        return self.pipeline == "image-text-to-text" or "vision" in self.tags or "multimodal" in self.tags

    @property
    def is_embedding(self) -> bool:
        return self.pipeline in ("feature-extraction", "sentence-similarity") or "embedding" in self.name.lower()

    @property
    def url(self) -> str:
        return f"{HF}/{self.id}"

    def estimated_spec(self, quant: str = "Q4_K_M") -> Optional[ModelSpec]:
        p = self.params_b
        if not p:
            return None
        return ModelSpec.estimate(p, quant, n_ctx_train=self.context_length)

    def days_since_update(self) -> Optional[int]:
        try:
            dt = datetime.fromisoformat(self.last_modified.replace("Z", "+00:00"))
        except ValueError:
            return None
        return (datetime.now(timezone.utc) - dt).days

    @classmethod
    def from_api(cls, d: dict) -> "HFModel":
        g = d.get("gguf") or {}
        card = d.get("cardData") or {}
        tags = d.get("tags") or []
        lic = card.get("license") or next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), "")
        base = card.get("base_model") or ""
        if isinstance(base, list):
            base = base[0] if base else ""
        template = g.get("chat_template") or ""
        st_total = (d.get("safetensors") or {}).get("total") if isinstance(d.get("safetensors"), dict) else None
        if not (isinstance(g.get("total"), (int, float)) and g["total"] > 0) and isinstance(st_total, (int, float)) \
                and st_total > 0:
            g = {**g, "total": st_total}
        return cls(
            id=d.get("id") or d.get("modelId", ""),
            downloads=int(d.get("downloads") or 0),
            likes=int(d.get("likes") or 0),
            last_modified=d.get("lastModified") or d.get("createdAt") or "",
            pipeline=d.get("pipeline_tag") or card.get("pipeline_tag") or "",
            tags=tags,
            params=int(g["total"]) if isinstance(g.get("total"), (int, float)) and g["total"] > 0 else None,
            context_length=int(g["context_length"]) if g.get("context_length") else None,
            architecture=g.get("architecture") or "",
            supports_tools=("tools" in template or "tool_call" in template),
            gated=bool(d.get("gated")),
            license=str(lic or ""),
            base_model=str(base),
        )


# ---------------------------------------------------------------- 직접 입력
_REF_URL = re.compile(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/", re.I)
_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.\-]*/[\w.\-]+$")


def parse_repo_ref(text: str) -> tuple[str, str]:
    """사용자가 넣은 모델 정보 → (저장소 ID, 파일/양자화 힌트).

    'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF', 'https://huggingface.co/<저장소>[/blob/main/<파일>]',
    'hf.co/<저장소>:Q4_K_M' (Ollama 형식) 모두 받는다. 알아볼 수 없으면 ValueError.
    """
    t = (text or "").strip().strip("\"'<>").rstrip("/")
    t = _REF_URL.sub("", t)
    t = t.split("?", 1)[0].split("#", 1)[0]
    hint = ""
    parts = t.split("/")
    if len(parts) >= 2 and parts[0] in ("models",):
        parts = parts[1:]
    if len(parts) > 2:
        # <저장소>/blob|resolve|tree/<리비전>/<경로>
        rest = parts[2:]
        if rest and rest[0] in ("blob", "resolve", "tree") and len(rest) >= 3:
            hint = "/".join(rest[2:])
        parts = parts[:2]
    repo = "/".join(parts)
    if ":" in repo:
        repo, hint = repo.split(":", 1)
    if not _REPO_RE.match(repo):
        raise ValueError("허깅페이스 모델은 '제작자/모델이름' 형식으로 넣어 주세요. 예: AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF")
    return repo, hint


def detect_format(m: HFModel) -> str:
    """저장소의 모델 형식: gguf | mlx | uzu | safetensors."""
    tags = {t.lower() for t in m.tags}
    if m.author.lower() == UZU_AUTHOR:
        return "uzu"
    if "gguf" in tags or m.architecture or m.id.lower().endswith("gguf"):
        return "gguf"
    if "mlx" in tags or "mlx" in m.id.lower():
        return "mlx"
    return "safetensors"


def hint_matches(q: "QuantFile", hint: str) -> bool:
    """입력에 들어 있던 파일 이름·양자화(예: Q4_K_M)가 이 파일과 맞는지."""
    if not hint:
        return False
    h = hint.lower()
    return any(Path(p).name.lower() == Path(h).name or p.lower() == h for p in q.paths) or q.quant.lower() == h


# ---------------------------------------------------------------- 파일 목록 분석
QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:I?Q[1-8](?:_[0-9A-Z]+)*|F16|BF16|F32|MXFP4(?:_MOE)?|TQ[12]_0))(?=[-_.]|$)", re.I)
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


@dataclass
class QuantFile:
    quant: str                 # 예: "Q4_K_M", "UD-Q4_K_XL"
    paths: list[str]           # 저장소 내 경로 (분할이면 여러 개, 순서대로)
    size: int
    sha256: list[Optional[str]] = field(default_factory=list)
    sizes: list[int] = field(default_factory=list)
    kind: str = "gguf"         # gguf | mlx | safetensors (뒤의 둘은 저장소 폴더 전체를 받는다)

    @property
    def filename(self) -> str:
        return Path(self.paths[0]).name

    @property
    def is_split(self) -> bool:
        return len(self.paths) > 1

    def bits_per_weight(self, params: Optional[float]) -> Optional[float]:
        return self.size * 8 / params if params else None


@dataclass
class RepoFiles:
    repo: str
    quants: list[QuantFile]
    mmproj: list[QuantFile]
    other_gguf: list[str]      # imatrix, MTP(초안 모델) 등 일반 사용자는 필요 없는 파일


def _quant_of(path: str) -> str:
    name = Path(path).name
    name = SPLIT_RE.sub(".gguf", name)
    m = None
    for m in QUANT_RE.finditer(name):
        pass  # 마지막 일치 사용 (모델 이름 속의 숫자보다 뒤쪽이 양자화 표기)
    return m.group(1).upper() if m else Path(name).stem


def parse_tree(repo: str, entries: list[dict]) -> RepoFiles:
    groups: dict[tuple[str, str], list[dict]] = {}
    mmproj: list[QuantFile] = []
    other: list[str] = []
    for e in entries:
        path = e.get("path", "")
        if e.get("type") != "file" or not path.lower().endswith(".gguf"):
            continue
        low = Path(path).name.lower()
        size = int((e.get("lfs") or {}).get("size") or e.get("size") or 0)
        sha = (e.get("lfs") or {}).get("oid")
        if "mmproj" in low:
            mmproj.append(QuantFile(_quant_of(path), [path], size, [sha], [size]))
            continue
        # imatrix, 추측 디코딩용 보조(초안) 모델(mtp-, dflash-, eagle-, draft)은 일반 사용자가 받을 파일이 아니다
        if "imatrix" in low or "lora" in low or low.startswith(("mtp-", "dflash-", "eagle-", "eagle3-", "draft-")) or \
                "-draft" in low or re.search(r"(^|/)(mtp|dflash|draft|eagle3?)/", path.lower()):
            other.append(path)
            continue
        m = SPLIT_RE.search(path)
        key = (str(Path(path).parent), SPLIT_RE.sub("", path) if m else path)
        groups.setdefault(key, []).append({"path": path, "size": size, "sha": sha})

    quants = []
    for items in groups.values():
        items.sort(key=lambda x: x["path"])
        quants.append(QuantFile(
            quant=_quant_of(items[0]["path"]),
            paths=[i["path"] for i in items],
            size=sum(i["size"] for i in items),
            sha256=[i["sha"] for i in items],
            sizes=[i["size"] for i in items],
        ))
    _disambiguate(quants)
    quants.sort(key=lambda q: q.size)
    mmproj.sort(key=lambda q: q.size)
    return RepoFiles(repo, quants, mmproj, other)


# 폴더형 모델(MLX/safetensors)에서 받을 파일과 건너뛸 파일
_REPO_KEEP = re.compile(r"\.(json|safetensors|model|tiktoken|txt|jinja|py)$|(^|/)tokenizer[^/]*$", re.I)
_REPO_SKIP = re.compile(r"(^|/)(readme|license|notice|use_policy)[^/]*$|^original/|^\.|\.(md|png|jpe?g|gif|pdf)$", re.I)


def repo_variant_label(repo: str, fmt: str) -> str:
    name = repo.split("/")[-1]
    if fmt == "uzu":
        m = re.search(r"-([SML])$", name)
        return f"Mirai-{m.group(1)}" if m else "Mirai"
    m = re.search(r"(\d)[-_]?bit", name, re.I)
    if m:
        return f"{m.group(1)}bit"
    for tag in ("AWQ", "GPTQ", "FP8", "MXFP4", "NVFP4", "BF16", "FP16"):
        if re.search(rf"(^|[-_.]){tag}([-_.]|$)", name, re.I):
            return tag
    return "BF16 (원본)" if fmt == "safetensors" else "기본"


def parse_repo_snapshot(repo: str, entries: list[dict], fmt: str) -> RepoFiles:
    """MLX/safetensors 저장소: 필요한 파일 전체를 하나의 '변형'으로 묶는다."""
    files = []
    for e in entries:
        path = e.get("path", "")
        if e.get("type") != "file" or _REPO_SKIP.search(path) or not _REPO_KEEP.search(path):
            continue
        size = int((e.get("lfs") or {}).get("size") or e.get("size") or 0)
        files.append((path, size, (e.get("lfs") or {}).get("oid")))
    if not any(p.lower().endswith(".safetensors") for p, _, _ in files):
        return RepoFiles(repo, [], [], [])
    files.sort()
    q = QuantFile(quant=repo_variant_label(repo, fmt), paths=[p for p, _, _ in files], size=sum(s for _, s, _ in files),
                  sha256=[h for _, _, h in files], sizes=[s for _, s, _ in files], kind=fmt)
    return RepoFiles(repo, [q], [], [])


def quant_hint(name: str, fmt: str) -> str:
    """저장소 이름으로 크기를 어림할 때 쓸 양자화 이름 (적합도 계산용)."""
    if fmt == "gguf":
        return "Q4_K_M"
    label = repo_variant_label(name, fmt)
    return {"8bit": "Q8_0", "6bit": "Q6_K", "5bit": "Q5_K_M", "4bit": "Q4_K_M", "3bit": "Q3_K_M", "2bit": "Q2_K",
            "Mirai-S": "Q3_K_M", "Mirai-M": "Q4_K_M", "Mirai-L": "Q8_0", "Mirai": "Q4_K_M",
            "AWQ": "Q4_K_M", "GPTQ": "Q4_K_M", "FP8": "Q8_0", "MXFP4": "Q4_0", "NVFP4": "Q4_0"}.get(label, "F16")


def _disambiguate(quants: list[QuantFile]) -> None:
    """같은 양자화 이름이 여러 개면(예: Q4_0 과 QAD-Q4_0) 파일 이름에서 구분되는 부분을 보여준다."""
    counts: dict[str, int] = {}
    for q in quants:
        counts[q.quant] = counts.get(q.quant, 0) + 1
    dups = [q for q in quants if counts[q.quant] > 1]
    if not dups:
        return
    stems = [SPLIT_RE.sub("", Path(q.paths[0]).name).removesuffix(".gguf") for q in quants]
    prefix = os.path.commonprefix(stems)
    cut = max(prefix.rfind("-"), prefix.rfind("."), prefix.rfind("_")) + 1 if prefix else 0
    for q in dups:
        stem = SPLIT_RE.sub("", Path(q.paths[0]).name).removesuffix(".gguf")
        label = stem[cut:] or stem
        parent = str(Path(q.paths[0]).parent)
        q.quant = label if label.upper() != q.quant or parent == "." else f"{parent}/{label}"


def recommend_quant(files: RepoFiles, system: SystemInfo, params: Optional[float],
                    ctx: int = 16384, n_ctx_train: Optional[int] = None) -> Optional[QuantFile]:
    """초보자용 추천 파일: 이 컴퓨터에서 '쾌적'하면서 품질과 속도의 균형이 좋은 것.

    - 문맥 16K로도 쾌적해야 하고, 파일이 쓸 수 있는 메모리의 80%를 넘지 않게 여유를 둔다
    - 9B 초과 모델은 6비트급까지만 (8비트는 품질 차이는 작고 느려진다), 작은 모델은 8비트까지
    """
    max_bpw = 8.6 if (params and params <= 9e9) else 6.8
    limit = system.fast_budget * 0.8
    best = None
    for q in files.quants:
        bpw = q.bits_per_weight(params)
        if bpw is not None and bpw > max_bpw:
            continue
        if bpw is None and (q.quant in ("F16", "BF16", "F32") or q.quant.endswith("Q8_0")):
            continue
        if q.size > limit:
            continue
        spec = ModelSpec(file_size=q.size, n_ctx_train=n_ctx_train)
        if assess_fit(system, spec, min(ctx, n_ctx_train or ctx)).fit == Fit.COMFORTABLE:
            best = q
    return best


# ---------------------------------------------------------------- 점수/필터
def score(model: HFModel, fit: Optional[Fit], trusted: bool, keyword_match: bool = False) -> float:
    s = math.log10(model.downloads + 10)
    s += {Fit.COMFORTABLE: 3.0, Fit.SLOW: 0.5, Fit.INSUFFICIENT: -6.0, None: -1.0}[fit]
    if trusted:
        s += 2.5
    if keyword_match:
        s += 2.0
    days = model.days_since_update()
    if days is not None:
        s += 0.8 if days < 120 else (0.3 if days < 365 else 0)
    if model.params_b:
        s += min(model.params_b, 40) / 40  # 같은 조건이면 큰(똑똑한) 모델을 조금 우대
    return s


def model_fit(model: HFModel, system: Optional[SystemInfo], fmt: str = "gguf") -> Optional[Fit]:
    if system is None:
        return None
    spec = model.estimated_spec(quant_hint(model.id, fmt))
    return assess_fit(system, spec, 8192).fit if spec else None


# ---------------------------------------------------------------- 클라이언트
class HFClient:
    EXPAND = ["downloads", "likes", "lastModified", "pipeline_tag", "tags", "gguf", "gated", "cardData"]
    INFO_EXPAND = EXPAND + ["safetensors"]

    def __init__(self, token: Optional[str] = None, cache_dir: Optional[Path] = None,
                 session: Optional[requests.Session] = None, catalog: Optional[Catalog] = None):
        self.token = token
        self.cache_dir = cache_dir or (config_dir() / "cache" / "hf")
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.catalog = catalog or Catalog.load()

    # ---- HTTP + 캐시
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / (hashlib.sha1(key.encode()).hexdigest() + ".json")

    def get_json(self, path: str, params: Optional[list[tuple[str, Any]]] = None, use_cache: bool = True) -> Any:
        key = path + "?" + "&".join(f"{k}={v}" for k, v in (params or []))
        cp = self._cache_path(key)
        if use_cache:
            try:
                if time.time() - cp.stat().st_mtime < CACHE_TTL:
                    return json.loads(cp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        try:
            r = self.session.get(HF + path, params=params, headers=self._headers(), timeout=20)
        except requests.RequestException as e:
            stale = self._read_stale(cp)
            if stale is not None:
                return stale
            raise HFError("허깅페이스에 연결할 수 없어요. 인터넷 연결을 확인해 주세요.") from e
        if r.status_code == 429:
            raise HFError("요청이 너무 많아 허깅페이스가 잠시 막았어요. 1~2분 뒤에 다시 시도해 주세요. "
                          "(허깅페이스 토큰을 설정하면 한도가 늘어나요)")
        if r.status_code in (401, 403):
            raise HFError("이 모델은 로그인(토큰)이 필요하거나 접근 승인이 필요해요.")
        if r.status_code == 404:
            raise HFError("모델을 찾을 수 없어요. 삭제되었거나 이름이 바뀌었을 수 있어요.")
        if r.status_code >= 400:
            raise HFError(f"허깅페이스 오류가 발생했어요 (HTTP {r.status_code}). 잠시 후 다시 시도해 주세요.")
        data = r.json()
        try:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
        return data

    @staticmethod
    def _read_stale(cp: Path) -> Any:
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    # ---- 검색
    def _query(self, q: dict, fmt: str, limit: int, sort: str, use_cache: bool) -> list[HFModel]:
        params: list[tuple[str, Any]] = ([("author", UZU_AUTHOR)] if fmt == "uzu"
                                         else [("filter", FORMAT_FILTERS.get(fmt, fmt))])
        for k, v in q.items():
            params.append((k, v))
        params += [("sort", sort), ("direction", -1), ("limit", limit)]
        params += [("expand[]", e) for e in self.EXPAND]
        data = self.get_json("/api/models", params, use_cache=use_cache)
        return [HFModel.from_api(d) for d in data if isinstance(d, dict)]

    def search(self, *, category: Optional[str] = None, text: str = "", fmt: str = "gguf",
               system: Optional[SystemInfo] = None, hide_risky: bool = True, trusted_only: bool = False,
               sort: str = "recommended", limit: int = 60, use_cache: bool = True) -> list[HFModel]:
        """카테고리 또는 검색어로 모델을 찾고, 필터링/정렬한 결과를 돌려준다."""
        cat = self.catalog.get(category) if category else None
        if text.strip():
            queries = [{"search": text.strip()}]
            if cat:
                queries = [{**q, "search": text.strip()} for q in cat.queries[:2]]
        elif cat:
            queries = cat.queries
        else:
            queries = [{}]
        api_sort = {"likes": "likes", "updated": "lastModified"}.get(sort, "downloads")
        per_query = 100 if (cat and (cat.max_params_b or cat.fit_only)) else limit

        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as ex:
            batches = list(ex.map(lambda q: self._query(q, fmt, per_query, api_sort, use_cache), queries))
        seen: dict[str, HFModel] = {}
        for batch in batches:
            for m in batch:
                seen.setdefault(m.id, m)
        models = list(seen.values())

        cat_trusted = bool(cat and cat.trusted_only)
        out = []
        for m in models:
            if fmt == "safetensors" and ("mlx" in m.tags or "gguf" in m.tags or "mlx" in m.id.lower()
                                         or m.author.lower() == UZU_AUTHOR):
                continue  # MLX/GGUF 저장소도 safetensors 태그가 붙어 있어 섞여 나온다
            if hide_risky and self.catalog.is_hidden(m.id):
                continue
            if (trusted_only or cat_trusted) and not self.catalog.is_trusted(m.author):
                continue
            if cat and cat.require_text and m.pipeline and m.pipeline not in self.catalog.text_pipelines:
                continue
            if cat and cat.id not in ("embedding",) and m.is_embedding and not text:
                continue
            if cat and cat.max_params_b and (m.params_b is None or m.params_b > cat.max_params_b):
                continue
            if cat and cat.fit_only and system and model_fit(m, system, fmt) != Fit.COMFORTABLE:
                continue
            out.append(m)

        if sort == "recommended":
            out.sort(key=lambda m: score(m, model_fit(m, system, fmt), self.catalog.is_trusted(m.author),
                                         bool(cat and cat.matches_keywords(m.id))), reverse=True)
        elif sort == "likes":
            out.sort(key=lambda m: m.likes, reverse=True)
        elif sort == "updated":
            out.sort(key=lambda m: m.last_modified, reverse=True)
        else:
            out.sort(key=lambda m: m.downloads, reverse=True)
        return out[:limit]

    # ---- 상세
    def model_info(self, repo: str, use_cache: bool = True) -> HFModel:
        """저장소 하나의 정보 (직접 입력용)."""
        d = self.get_json(f"/api/models/{repo}", [("expand[]", e) for e in self.INFO_EXPAND], use_cache=use_cache)
        if not isinstance(d, dict) or not (d.get("id") or d.get("modelId")):
            raise HFError("모델 정보를 읽지 못했어요.")
        return HFModel.from_api(d)

    def list_files(self, repo: str, use_cache: bool = True, fmt: str = "gguf") -> RepoFiles:
        data = self.get_json(f"/api/models/{repo}/tree/main", [("recursive", "true")], use_cache=use_cache)
        entries = data if isinstance(data, list) else []
        if fmt in ("mlx", "safetensors", "uzu"):
            return parse_repo_snapshot(repo, entries, fmt)
        return parse_tree(repo, entries)

    def readme_summary(self, repo: str, max_chars: int = 700) -> str:
        cp = self._cache_path("readme:" + repo)
        try:
            if time.time() - cp.stat().st_mtime < CACHE_TTL:
                return cp.read_text(encoding="utf-8")
        except OSError:
            pass
        try:
            r = self.session.get(f"{HF}/{repo}/raw/main/README.md", headers=self._headers(), timeout=15)
        except requests.RequestException:
            return ""
        if r.status_code != 200:
            return ""
        text = summarize_readme(r.text, max_chars)
        try:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(text, encoding="utf-8")
        except OSError:
            pass
        return text

    def resolve_url(self, repo: str, path: str, revision: str = "main") -> str:
        return f"{HF}/{repo}/resolve/{revision}/{path}"


def summarize_readme(md: str, max_chars: int = 700) -> str:
    """모델 카드에서 앞부분 설명 문단만 뽑는다 (메타데이터, 이미지, 표, 코드 제외)."""
    md = re.sub(r"^---\n.*?\n---\n", "", md, flags=re.S)
    md = re.sub(r"```.*?```", "", md, flags=re.S)
    md = re.sub(r"<[^>]+>", "", md)
    paras = []
    for block in re.split(r"\n\s*\n", md):
        b = block.strip()
        if not b or b.startswith(("#", "|", "!", ">")) or b.startswith("[!["):
            continue
        b = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", b)
        b = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", b)
        b = re.sub(r"[*_`]{1,3}", "", b).strip()
        lines = [ln.strip() for ln in b.splitlines() if ln.strip()]
        if len(b) < 30 or (lines and sum(len(ln) for ln in lines) / len(lines) < 25):
            continue  # 링크 목록·배지 같은 짧은 줄 묶음은 설명이 아님
        paras.append(b)
        if sum(len(p) for p in paras) >= max_chars:
            break
    text = "\n\n".join(paras)
    return text[:max_chars].rstrip() + ("…" if len(text) > max_chars else "")

