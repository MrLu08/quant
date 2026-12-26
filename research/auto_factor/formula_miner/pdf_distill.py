"""研报知识蒸馏（Pdf2Fac）：零依赖 PDF 抽取、JSONL/JSON 种子治理与正式因子库对齐。

纯标准库实现，跨平台通用：
- macOS 默认通过 `/usr/bin/osascript -l JavaScript` 调用系统原生 `PDFKit` 抽取正文，
  回退 `/usr/bin/swift -` 或 `pdftotext`；Linux 环境优先使用 `pdftotext`；
- 校验每张 Seed Card 的 6 个蒸馏核心字段、对齐 `factors.jsonl` 的治理字段
  （`version`, `name_cn`, `asset_class`, `paradigm`, `expected_sign`, `freq`, `data_deps`, `tags`, `created_at`）、
  DSL 合法性（`ast_guard` 4 关）与语义非重复（`pruner`）；
- 支持 `.jsonl`（主格式）与 `.json`（兼容格式）双格式读写，并提供仅内存转换的
  `build_factor_record_draft()` 供未来通过 2026 OOS 盲测后无痛对接 `research/factors/store.py`。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

from research.auto_factor.common.llm_client import DEFAULT_SECRETS_PATH
from research.auto_factor.common.trajectory import atomic_write_text, load_records
from research.auto_factor.formula_miner.ast_guard import (
    DSLNode,
    extract_intra_calls,
    extract_required_fields,
    parse_dsl,
    validate_formula,
)
from research.auto_factor.formula_miner.dsl import format_dsl_prompt_reference
from research.auto_factor.formula_miner.pruner import (
    ECONOMIC_FAMILIES,
    check_semantic_duplicate,
    classify_factor_family,
    format_dsl,
    is_sign_inverted_record,
    simplify_ast,
)
from research.factors.store import VALID_ASSET_CLASSES, VALID_PARADIGMS

DEFAULT_SEED_CARDS_PATH = Path(__file__).resolve().parent / "seed_cards_v3.jsonl"

SEED_CARD_REQUIRED_FIELDS: tuple[str, ...] = (
    "seed_id",
    "report_source",
    "family",
    "hypothesis",
    "expr",
    "dsl_approximation_note",
)

SEED_CARD_GOVERNANCE_FIELDS: tuple[str, ...] = (
    "version",
    "name_cn",
    "asset_class",
    "paradigm",
    "expected_sign",
    "freq",
    "data_deps",
    "tags",
    "created_at",
)

FAMILY_TO_CATEGORY_MAP: dict[str, str] = {
    "reversal_trend": "reversal",
    "volatility_tail": "volatility",
    "liquidity_volume": "liquidity",
    "volume_price": "volume_price",
    "intraday_overnight": "intraday_micro",
}

_ADJ_PRICE_OR_RET_FIELDS: frozenset[str] = frozenset(
    {
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
    }
)
_DAY_K_FIELDS: frozenset[str] = frozenset(
    {
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "volume",
        "amount",
        "circ_mv",
    }
)
_VALUATION_FIELDS: frozenset[str] = frozenset({"turn", "circ_mv"})
_FUND_FLOW_FIELDS: frozenset[str] = frozenset({"buy_value", "sell_value"})

_SEED_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{1,47}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

_JXA_EXTRACT_SCRIPT = r"""
ObjC.import("PDFKit");
ObjC.import("Foundation");

function run(argv) {
  if (!argv || argv.length < 1) {
    throw new Error("Missing pdf_path argument");
  }
  var pdfPath = ObjC.unwrap(argv[0]);
  var startPage = argv.length >= 2 && argv[1] ? parseInt(ObjC.unwrap(argv[1]), 10) : 1;
  var endPage = argv.length >= 3 && argv[2] ? parseInt(ObjC.unwrap(argv[2]), 10) : 0;
  var url = $.NSURL.fileURLWithPath(pdfPath);
  var doc = $.PDFDocument.alloc.initWithURL(url);
  if (!doc || doc.isNil()) {
    throw new Error("Failed to open PDF: " + pdfPath);
  }
  var total = doc.pageCount;
  var firstIdx = Math.max(0, (startPage > 0 ? startPage : 1) - 1);
  var limit = endPage > 0 ? Math.min(total, endPage) : total;
  var pages = [];
  for (var i = firstIdx; i < limit; i++) {
    var page = doc.pageAtIndex(i);
    var txt = page ? ObjC.unwrap(page.string) : "";
    pages.push({ page: i + 1, text: txt || "" });
  }
  return JSON.stringify({ page_count: total, pages: pages });
}
""".strip()

_SWIFT_EXTRACT_SCRIPT = r"""
import Foundation
import PDFKit

let args = CommandLine.arguments
if args.count < 2 {
    fputs("Missing pdf_path argument\n", stderr)
    exit(2)
}
let pdfPath = args[1]
let startPage = args.count >= 3 ? max(1, Int(args[2]) ?? 1) : 1
let endPage = args.count >= 4 ? (Int(args[3]) ?? 0) : 0
let url = URL(fileURLWithPath: pdfPath)
guard let doc = PDFDocument(url: url) else {
    fputs("Failed to open PDF: \(pdfPath)\n", stderr)
    exit(1)
}
let total = doc.pageCount
let firstIdx = max(0, startPage - 1)
let limit = endPage > 0 ? min(total, endPage) : total
var pages: [[String: Any]] = []
if firstIdx < limit {
    for i in firstIdx..<limit {
        let txt = doc.page(at: i)?.string ?? ""
        pages.append(["page": i + 1, "text": txt])
    }
}
let payload: [String: Any] = ["page_count": total, "pages": pages]
let data = try JSONSerialization.data(withJSONObject: payload, options: [])
print(String(data: data, encoding: .utf8) ?? "{}")
""".strip()


@dataclass(frozen=True)
class SeedCardValidationResult:
    """单张研报种子卡片的静态、治理字段与语义校验结果。"""

    ok: bool
    seed_id: str
    expr: str
    canonical_expr: str | None = None
    inferred_family: str | None = None
    depth: int = 0
    size: int = 0
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _clean_page_text(raw: str) -> str:
    cleaned = _CONTROL_CHARS_RE.sub("", raw or "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    lines = [ln.strip() for ln in cleaned.split("\n")]
    out_lines: list[str] = []
    blank_streak = 0
    for ln in lines:
        if not ln:
            blank_streak += 1
            if blank_streak <= 1:
                out_lines.append("")
        else:
            blank_streak = 0
            out_lines.append(ln)
    return "\n".join(out_lines).strip()


def _format_pages_output(pages: Sequence[tuple[int, str]]) -> str:
    blocks: list[str] = []
    for page_no, raw_text in pages:
        cleaned = _clean_page_text(raw_text)
        if cleaned:
            blocks.append(f"--- Page {page_no} ---\n{cleaned}")
    return "\n\n".join(blocks).strip()


def parse_page_range(spec: str) -> tuple[int, int]:
    """解析 `'4-14'` 或 `'7'` 格式的 1-based 页码区间。"""
    text = str(spec or "").strip()
    if not text:
        raise ValueError("Page range cannot be empty")
    if "-" in text:
        left, right = text.split("-", 1)
        start_p = int(left.strip())
        end_p = int(right.strip())
    else:
        start_p = int(text)
        end_p = start_p
    if start_p < 1 or end_p < start_p:
        raise ValueError(f"Invalid page range {spec!r}: expected 1 <= start <= end")
    return start_p, end_p


def _resolve_page_bounds(
    start_page: int | None,
    end_page: int | None,
    max_pages: int | None,
) -> tuple[int, int | None]:
    first = 1 if start_page is None else int(start_page)
    if first < 1:
        raise ValueError(f"start_page must be >= 1, got {first}")
    if end_page is not None:
        last: int | None = int(end_page)
        if last < first:
            raise ValueError(f"end_page ({last}) must be >= start_page ({first})")
    elif max_pages is not None and int(max_pages) > 0:
        last = first + int(max_pages) - 1
    else:
        last = None
    return first, last


def _extract_via_osascript(pdf_path: Path, start_page: int, end_page: int | None) -> str:
    cmd = ["/usr/bin/osascript", "-l", "JavaScript", "-", str(pdf_path), str(int(start_page))]
    if end_page is not None and end_page > 0:
        cmd.append(str(int(end_page)))
    proc = subprocess.run(
        cmd,
        input=_JXA_EXTRACT_SCRIPT,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"osascript PDFKit failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads((proc.stdout or "").strip())
    pages = [(int(item["page"]), str(item.get("text") or "")) for item in payload.get("pages") or []]
    return _format_pages_output(pages)


def _extract_via_swift(pdf_path: Path, start_page: int, end_page: int | None) -> str:
    swift_bin = shutil.which("swift") or "/usr/bin/swift"
    cmd = [swift_bin, "-", str(pdf_path), str(int(start_page))]
    if end_page is not None and end_page > 0:
        cmd.append(str(int(end_page)))
    proc = subprocess.run(
        cmd,
        input=_SWIFT_EXTRACT_SCRIPT,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"swift PDFKit failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads((proc.stdout or "").strip())
    pages = [(int(item["page"]), str(item.get("text") or "")) for item in payload.get("pages") or []]
    return _format_pages_output(pages)


def _extract_via_pdftotext(pdf_path: Path, start_page: int, end_page: int | None) -> str:
    bin_path = shutil.which("pdftotext")
    if not bin_path:
        raise RuntimeError("pdftotext binary not found")
    cmd = [bin_path, "-enc", "UTF-8", "-f", str(int(start_page))]
    if end_page is not None and end_page > 0:
        cmd.extend(["-l", str(int(end_page))])
    cmd.extend([str(pdf_path), "-"])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pdftotext failed ({proc.returncode}): {proc.stderr.strip()}")
    raw_pages = (proc.stdout or "").split("\f")
    pages = [(idx, page_txt) for idx, page_txt in enumerate(raw_pages, start=int(start_page)) if page_txt.strip()]
    return _format_pages_output(pages)


def extract_pdf_text(
    pdf_path: Path | str,
    *,
    start_page: int | None = None,
    end_page: int | None = None,
    max_pages: int | None = None,
    backend: str = "auto",
) -> str:
    """零依赖抽取 PDF 文本，支持页码区间过滤，返回带页码标记的清洗文本。"""
    target = Path(pdf_path)
    if not target.exists():
        raise FileNotFoundError(f"PDF file not found: {target}")
    first_page, last_page = _resolve_page_bounds(start_page, end_page, max_pages)

    if backend == "auto":
        if sys.platform == "darwin":
            order = ("osascript", "swift", "pdftotext")
        else:
            order = ("pdftotext",)
    else:
        order = (backend,)

    runners = {
        "osascript": _extract_via_osascript,
        "swift": _extract_via_swift,
        "pdftotext": _extract_via_pdftotext,
    }
    errors: list[str] = []
    for name in order:
        fn = runners.get(name)
        if fn is None:
            raise ValueError(f"Unsupported PDF extraction backend: {name!r}")
        try:
            text = fn(target, first_page, last_page)
            if text.strip():
                return text
            errors.append(f"{name}: extracted empty text")
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    raise RuntimeError(f"All PDF extraction backends failed for {target}: {'; '.join(errors)}")


def infer_data_deps_and_freq(
    expr_or_node: str | DSLNode,
    *,
    allow_min_k: bool = True,
) -> tuple[list[str], str]:
    """从统一 DSL 表达式 AST 自动推导底层数据依赖 `data_deps` 与频率 `freq`。"""
    node = parse_dsl(expr_or_node, allow_min_k=bool(allow_min_k)) if isinstance(expr_or_node, str) else expr_or_node
    fields = extract_required_fields(node)
    uses_min_k = bool(extract_intra_calls(node))
    uses_adj_price = bool(fields & _ADJ_PRICE_OR_RET_FIELDS)

    deps: list[str] = []
    if uses_min_k:
        deps.append("raw/min_k")
    if fields & _DAY_K_FIELDS:
        deps.append("raw/day_k")
    if uses_adj_price:
        deps.append("raw/stock_adj_factor")
    if fields & _VALUATION_FIELDS:
        deps.append("raw/valuation_daily")
    if fields & _FUND_FLOW_FIELDS:
        deps.append("raw/fund_flow_daily")
    deps.append("raw/stock_directory")

    freq = "min1_agg" if uses_min_k else "daily"
    return deps, freq


def normalize_seed_card(
    card: Mapping[str, Any],
    *,
    allow_min_k: bool = False,
    default_created_at: str | None = None,
) -> dict[str, Any]:
    """标准化研报种子卡片为完整 15 字段（6 蒸馏核心 + 9 正式因子库治理对齐字段）。"""
    seed_id = str(card.get("seed_id") or "").strip()
    expr = str(card.get("expr") or "").strip()
    inferred_deps, inferred_freq = infer_data_deps_and_freq(expr, allow_min_k=allow_min_k)

    raw_deps = card.get("data_deps")
    data_deps = [str(d).strip() for d in raw_deps] if isinstance(raw_deps, list) and raw_deps else inferred_deps

    raw_tags = card.get("tags")
    if isinstance(raw_tags, list) and raw_tags:
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    else:
        tags = ["pdf_seed", "pv_daily" if inferred_freq == "daily" else "min1_agg"]

    created_at = str(card.get("created_at") or default_created_at or date.today().isoformat()).strip()

    return {
        "seed_id": seed_id,
        "version": str(card.get("version") or "v1").strip(),
        "name_cn": str(card.get("name_cn") or seed_id).strip(),
        "asset_class": str(card.get("asset_class") or "cn_stock").strip(),
        "paradigm": str(card.get("paradigm") or "cross_section").strip(),
        "family": str(card.get("family") or "").strip(),
        "expr": expr,
        "expected_sign": int(card.get("expected_sign", 1)),
        "hypothesis": str(card.get("hypothesis") or "").strip(),
        "report_source": str(card.get("report_source") or "").strip(),
        "dsl_approximation_note": str(card.get("dsl_approximation_note") or "").strip(),
        "freq": str(card.get("freq") or inferred_freq).strip(),
        "data_deps": data_deps,
        "tags": tags,
        "created_at": created_at,
    }


def validate_seed_card(
    card: Mapping[str, Any],
    *,
    existing_exprs: Sequence[str] = (),
    existing_records: Sequence[Mapping[str, Any]] = (),
    allow_min_k: bool = False,
    require_min_k_fields: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
    max_similarity: float = 0.75,
) -> SeedCardValidationResult:
    """校验单张研报种子卡片（Schema + 治理对齐字段 + AST 4 关 + 语义去重 + 家族核验）。"""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(card, Mapping):
        return SeedCardValidationResult(
            ok=False,
            seed_id="",
            expr="",
            errors=("Seed card must be a mapping",),
        )

    seed_id = str(card.get("seed_id") or "").strip()
    expr = str(card.get("expr") or "").strip()
    family = str(card.get("family") or "").strip()

    for field in SEED_CARD_REQUIRED_FIELDS:
        val = card.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Missing or empty required field '{field}'")

    if seed_id and not _SEED_ID_RE.match(seed_id):
        errors.append(f"Invalid seed_id '{seed_id}': must match ^[a-z0-9][a-z0-9_]{{1,47}}$")

    if family and family not in ECONOMIC_FAMILIES:
        errors.append(f"Invalid family '{family}': must be one of {ECONOMIC_FAMILIES}")

    if "asset_class" in card and card.get("asset_class") is not None:
        ac = card.get("asset_class")
        if ac not in VALID_ASSET_CLASSES:
            errors.append(f"Invalid asset_class {ac!r}: must be one of {sorted(VALID_ASSET_CLASSES)}")

    if "paradigm" in card and card.get("paradigm") is not None:
        pg = card.get("paradigm")
        if pg not in VALID_PARADIGMS:
            errors.append(f"Invalid paradigm {pg!r}: must be one of {sorted(VALID_PARADIGMS)}")

    if "expected_sign" in card and card.get("expected_sign") is not None:
        es = card.get("expected_sign")
        if isinstance(es, bool) or es not in (1, -1):
            errors.append(f"Invalid expected_sign {es!r}: must be 1 or -1")

    if "tags" in card and card.get("tags") is not None:
        tags = card.get("tags")
        if not isinstance(tags, list) or not all(isinstance(t, str) and t.strip() for t in tags):
            errors.append("Invalid 'tags': must be a list of non-empty strings")

    if not expr:
        return SeedCardValidationResult(
            ok=False,
            seed_id=seed_id,
            expr=expr,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    guard = validate_formula(
        expr,
        existing_exprs=existing_exprs,
        allow_min_k=allow_min_k,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_similarity=max_similarity,
    )
    if not guard.ok:
        errors.append(f"AST:{guard.reason}")

    sem = check_semantic_duplicate(expr, existing_records, allow_min_k=allow_min_k)
    if sem.is_dup:
        errors.append(f"Semantic:{sem.reason}")

    canonical_expr: str | None = None
    inferred_family: str | None = None
    depth = guard.depth
    size = guard.size
    try:
        node = simplify_ast(parse_dsl(expr, allow_min_k=allow_min_k))
        canonical_expr = format_dsl(node)
        depth = guard.depth or node.depth
        size = guard.size or node.size
        inferred_family = classify_factor_family(node, allow_min_k=allow_min_k)
        if family and inferred_family != family:
            warnings.append(
                f"Declared family '{family}' differs from inferred family '{inferred_family}'"
            )

        inferred_deps, inferred_freq = infer_data_deps_and_freq(node, allow_min_k=allow_min_k)
        if require_min_k_fields:
            if not extract_intra_calls(node):
                errors.append("Formula must reference at least one intra_* intraday operator")
        if "freq" in card and card.get("freq") is not None and str(card.get("freq")).strip() != inferred_freq:
            errors.append(f"freq={card.get('freq')!r} mismatches AST-inferred freq={inferred_freq!r}")

        if "data_deps" in card and card.get("data_deps") is not None:
            deps = card.get("data_deps")
            if not isinstance(deps, list) or not deps or not all(isinstance(d, str) and d.strip() for d in deps):
                errors.append("'data_deps' must be a non-empty list of strings")
            else:
                dep_set = {d.strip() for d in deps}
                if inferred_freq == "min1_agg" and "raw/min_k" not in dep_set:
                    errors.append("AST uses min_k fields so 'data_deps' must include 'raw/min_k'")
                if "raw/stock_adj_factor" in inferred_deps and "raw/stock_adj_factor" not in dep_set:
                    errors.append("AST uses adjusted price/return fields so 'data_deps' must include 'raw/stock_adj_factor'")
                if "raw/valuation_daily" in inferred_deps and "raw/valuation_daily" not in dep_set:
                    errors.append("AST uses turn/circ_mv fields so 'data_deps' must include 'raw/valuation_daily'")
                if "raw/fund_flow_daily" in inferred_deps and "raw/fund_flow_daily" not in dep_set:
                    errors.append("AST uses buy_value/sell_value fields so 'data_deps' must include 'raw/fund_flow_daily'")
    except ValueError:
        pass

    return SeedCardValidationResult(
        ok=len(errors) == 0,
        seed_id=seed_id,
        expr=expr,
        canonical_expr=canonical_expr,
        inferred_family=inferred_family,
        depth=depth,
        size=size,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def validate_seed_cards(
    cards: Sequence[Mapping[str, Any]],
    *,
    allow_min_k: bool = False,
    require_min_k_fields: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
    max_similarity: float = 0.75,
) -> tuple[list[dict[str, Any]], list[SeedCardValidationResult]]:
    """逐条校验一批研报种子卡片并执行跨卡片唯一性、骨架与语义查重。"""
    accepted: list[dict[str, Any]] = []
    results: list[SeedCardValidationResult] = []
    seen_ids: set[str] = set()
    existing_exprs: list[str] = []
    existing_records: list[dict[str, Any]] = []

    for card in cards:
        res = validate_seed_card(
            card,
            existing_exprs=existing_exprs,
            existing_records=existing_records,
            allow_min_k=allow_min_k,
            require_min_k_fields=require_min_k_fields,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_similarity=max_similarity,
        )
        errs = list(res.errors)
        if res.seed_id and res.seed_id in seen_ids:
            errs.append(f"Duplicate seed_id '{res.seed_id}'")

        final_res = SeedCardValidationResult(
            ok=len(errs) == 0,
            seed_id=res.seed_id,
            expr=res.expr,
            canonical_expr=res.canonical_expr,
            inferred_family=res.inferred_family,
            depth=res.depth,
            size=res.size,
            errors=tuple(errs),
            warnings=res.warnings,
        )
        results.append(final_res)

        if final_res.ok:
            seen_ids.add(final_res.seed_id)
            existing_exprs.append(final_res.expr)
            existing_records.append({"expr": final_res.expr, "passed": True, "fail_reasons": []})
            accepted.append(normalize_seed_card(card, allow_min_k=allow_min_k))

    return accepted, results


def _read_raw_seed_cards(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} invalid JSON: {exc}") from exc
            if not isinstance(obj, Mapping):
                raise ValueError(f"{path}:{lineno} expected JSON object, got {type(obj).__name__}")
            rows.append(dict(obj))
        return rows

    raw_obj = json.loads(raw_text)
    if isinstance(raw_obj, Mapping):
        raw_cards = raw_obj.get("cards")
        if raw_cards is None:
            raise ValueError(f"Seed cards object in {path} must contain 'cards' list")
    elif isinstance(raw_obj, list):
        raw_cards = raw_obj
    else:
        raise ValueError(f"Unsupported seed cards JSON format in {path}")
    return [dict(c) for c in raw_cards]


def load_seed_cards(
    path: Path | str,
    *,
    validate: bool = True,
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
    max_similarity: float = 0.75,
) -> list[dict[str, Any]]:
    """从 `.jsonl`（主格式）或 `.json`（兼容格式）读取研报种子卡片。"""
    target = Path(path)
    raw_cards = _read_raw_seed_cards(target)
    if not validate:
        return raw_cards

    accepted, results = validate_seed_cards(
        raw_cards,
        allow_min_k=allow_min_k,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_similarity=max_similarity,
    )
    failed = [r for r in results if not r.ok]
    if failed:
        details = "; ".join(f"{r.seed_id or r.expr}: {', '.join(r.errors)}" for r in failed)
        raise ValueError(f"Invalid seed cards in {target}: {details}")
    return accepted


def save_seed_cards(
    path: Path | str,
    cards: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, Any] | None = None,
    allow_min_k: bool = False,
) -> Path:
    """原子化写入结构化研报种子卡片（`.jsonl` 按行写入，`.json` 兼容写入）。"""
    target = Path(path)
    normalized = [normalize_seed_card(c, allow_min_k=allow_min_k) for c in cards]
    if target.suffix.lower() == ".jsonl":
        content = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in normalized)
        atomic_write_text(target, content)
        return target

    payload: Any = (
        {**dict(metadata), "count": len(normalized), "cards": normalized}
        if metadata is not None
        else normalized
    )
    atomic_write_text(target, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return target


def build_factor_record_draft(
    card: Mapping[str, Any],
    *,
    entrypoint: str = "",
    status: str = "proposed",
    preprocess_profile: str = "mad5_ols_swl1_logcircmv_zscore",
    status_reason: str = "auto_factor研报种子候选（待IS纯净评测与2026 OOS盲测确认）",
    today: str | None = None,
    allow_min_k: bool = True,
) -> dict[str, Any]:
    """纯内存生成对齐 `research/factors/factors.jsonl` 规范的因子草稿（绝不自动落盘正式库）。"""
    norm = normalize_seed_card(card, allow_min_k=allow_min_k)
    family = norm["family"]
    category = FAMILY_TO_CATEGORY_MAP.get(family, family)
    now_iso = today or date.today().isoformat()
    return {
        "factor_id": norm["seed_id"],
        "version": norm["version"],
        "name_cn": norm["name_cn"],
        "asset_class": norm["asset_class"],
        "paradigm": norm["paradigm"],
        "category": category,
        "formula": norm["expr"],
        "expected_sign": norm["expected_sign"],
        "economic_logic": norm["hypothesis"],
        "source_ref": norm["report_source"],
        "entrypoint": entrypoint,
        "params": {
            "dsl_expr": norm["expr"],
            "family": family,
            "dsl_approximation_note": norm["dsl_approximation_note"],
        },
        "data_deps": norm["data_deps"],
        "freq": norm["freq"],
        "preprocess_profile": preprocess_profile,
        "status": status,
        "status_reason": status_reason,
        "latest_eval_id": None,
        "tags": norm["tags"],
        "created_at": norm["created_at"],
        "updated_at": now_iso,
    }


def build_distill_messages(
    report_text: str,
    *,
    report_source: str,
    target_count: int = 4,
    allow_min_k: bool = False,
    require_min_k_fields: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> list[dict[str, str]]:
    """构造用于大模型自动化提炼研报因子的提示词。"""
    dsl_ref = format_dsl_prompt_reference(
        allow_min_k=allow_min_k,
        max_depth=max_depth,
        max_nodes=max_nodes,
    )
    families_str = ", ".join(ECONOMIC_FAMILIES)
    sys_msg = (
        "You are a senior quantitative researcher distilling equity research reports into strict unified v3 DSL alpha factors "
        "(10 pure raw daily fields + 42 strictly causal operators).\n"
        "Translate the report's core economic insights into faithful, strictly causal DSL expressions.\n"
        "You MUST use ONLY the allowed fields, operators, windows, and powers below.\n\n"
        f"{dsl_ref}\n"
        f"Allowed `family` values: {families_str}.\n"
        "`seed_id` must match `^[a-z0-9][a-z0-9_]{1,47}$` (lowercase letters, digits, underscores; include a short source prefix to avoid collisions).\n"
        "Output ONLY a valid JSON array of objects, each with EXACTLY these 6 string fields:\n"
        '[{"seed_id": "short_snake_id", "report_source": "...", "family": "...", '
        '"hypothesis": "1-2 concise sentences", "expr": "DSL_FORMULA", '
        '"dsl_approximation_note": "how the DSL approximates the original report construct"}]'
    )
    if allow_min_k and require_min_k_fields:
        min_k_focus = (
            "\nIMPORTANT: Intraday reduction operators `intra_*(sess, filt)` are ENABLED. Every distilled seed card "
            "MUST reference at least one `intra_*(sess, filt)` operator, optionally combined with daily raw fields.\n"
        )
    elif allow_min_k:
        min_k_focus = (
            "\nNOTE: Intraday reduction operators `intra_*(sess, filt)` are ENABLED alongside daily raw fields "
            "(OHLCVA, `turn`, `circ_mv`, `buy_value`, `sell_value`). Freely choose bare `intra_*`, smoothed `ts_*(intra_*, d)`, "
            "cross-frequency interactions, or pure daily formulas — whichever is most faithful to the report's core mechanism.\n"
        )
    else:
        min_k_focus = ""
    user_msg = (
        f"Report source: {report_source}\n"
        f"Distill {int(target_count)} distinct, high-fidelity DSL seed cards from the report excerpt below. "
        "Choose economically sound signs (expected positive Q10 LongEx after 31 SW-L1 + log_circ_mv neutralization).\n"
        f"{min_k_focus}\n"
        f"### Report Excerpt\n{report_text}"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def merge_seed_cards(
    existing_cards: Sequence[Mapping[str, Any]],
    new_cards: Sequence[Mapping[str, Any]],
    *,
    allow_min_k: bool = False,
    require_min_k_fields: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
    max_similarity: float = 0.75,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[SeedCardValidationResult]]:
    """将新蒸馏的 Seed Cards 增量合入既有种子库（跨池 ID/骨架/语义联合去重）。"""
    accepted_base, base_results = validate_seed_cards(
        existing_cards,
        allow_min_k=allow_min_k,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_similarity=max_similarity,
    )
    if len(accepted_base) != len(base_results):
        bad = [f"{r.seed_id}: {'; '.join(r.errors)}" for r in base_results if not r.ok]
        raise ValueError(f"Existing seed pool contains invalid cards: {'; '.join(bad)}")

    merged: list[dict[str, Any]] = list(accepted_base)
    newly_accepted: list[dict[str, Any]] = []
    new_results: list[SeedCardValidationResult] = []
    seen_ids: set[str] = {str(c["seed_id"]) for c in accepted_base}
    existing_exprs: list[str] = [str(c["expr"]) for c in accepted_base]
    existing_records: list[dict[str, Any]] = [
        {"expr": str(c["expr"]), "passed": True, "fail_reasons": []} for c in accepted_base
    ]

    for card in new_cards:
        res = validate_seed_card(
            card,
            existing_exprs=existing_exprs,
            existing_records=existing_records,
            allow_min_k=allow_min_k,
            require_min_k_fields=require_min_k_fields,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_similarity=max_similarity,
        )
        errs = list(res.errors)
        if res.seed_id and res.seed_id in seen_ids:
            errs.append(f"Duplicate seed_id '{res.seed_id}'")

        final_res = SeedCardValidationResult(
            ok=len(errs) == 0,
            seed_id=res.seed_id,
            expr=res.expr,
            canonical_expr=res.canonical_expr,
            inferred_family=res.inferred_family,
            depth=res.depth,
            size=res.size,
            errors=tuple(errs),
            warnings=res.warnings,
        )
        new_results.append(final_res)

        if final_res.ok:
            norm = normalize_seed_card(
                card,
                allow_min_k=allow_min_k,
            )
            seen_ids.add(final_res.seed_id)
            existing_exprs.append(final_res.expr)
            existing_records.append({"expr": final_res.expr, "passed": True, "fail_reasons": []})
            merged.append(norm)
            newly_accepted.append(norm)

    return merged, newly_accepted, new_results


def _slugify_seed_id(raw_id: str, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(raw_id or "").strip().lower()).strip("_")[:48].rstrip("_")
    if len(slug) < 2:
        return fallback
    if not slug[0].isalnum():
        slug = f"s_{slug}"[:48].rstrip("_")
    return slug


def distill_text_with_llm(
    report_text: str,
    llm_client: Any,
    *,
    report_source: str,
    target_count: int = 4,
    max_chars: int = 24000,
    allow_min_k: bool = False,
    require_min_k_fields: bool = False,
    temperature: float = 0.2,
    max_tokens: int = 65536,
    existing_cards: Sequence[Mapping[str, Any]] = (),
    max_depth: int = 7,
    max_nodes: int = 20,
    max_similarity: float = 0.75,
) -> list[dict[str, Any]]:
    """端到端调用 LLM 将单篇研报纯文本蒸馏为通过统一 DSL 校验与跨库去重的 Seed Cards。"""
    src = str(report_source or "report").strip()
    excerpt = str(report_text or "")[: int(max_chars)]
    messages = build_distill_messages(
        excerpt,
        report_source=src,
        target_count=target_count,
        allow_min_k=allow_min_k,
        require_min_k_fields=require_min_k_fields,
        max_depth=max_depth,
        max_nodes=max_nodes,
    )
    stage_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", src)[:24].strip("_") or "report"
    parsed, _ = llm_client.chat_json(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        round_id=0,
        stage=f"pdf_distill_{stage_slug}",
    )
    if isinstance(parsed, Mapping):
        raw_items = parsed.get("cards") or parsed.get("factors") or [parsed]
    elif isinstance(parsed, list):
        raw_items = parsed
    else:
        raw_items = []

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, Mapping):
            continue
        card = {field: str(item.get(field) or "").strip() for field in SEED_CARD_REQUIRED_FIELDS}
        if not card["report_source"]:
            card["report_source"] = src
        card["seed_id"] = _slugify_seed_id(card["seed_id"], f"seed_{idx:02d}")
        normalized.append(card)

    if existing_cards:
        _, newly_accepted, _ = merge_seed_cards(
            existing_cards,
            normalized,
            allow_min_k=allow_min_k,
            require_min_k_fields=require_min_k_fields,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_similarity=max_similarity,
        )
        return newly_accepted

    accepted, _ = validate_seed_cards(
        normalized,
        allow_min_k=allow_min_k,
        require_min_k_fields=require_min_k_fields,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_similarity=max_similarity,
    )
    return accepted


def distill_pdf_with_llm(
    pdf_path: Path | str,
    llm_client: Any,
    *,
    report_source: str | None = None,
    target_count: int = 4,
    start_page: int | None = None,
    end_page: int | None = None,
    max_pages: int | None = 16,
    max_chars: int = 24000,
    allow_min_k: bool = False,
    require_min_k_fields: bool = False,
    temperature: float = 0.2,
    max_tokens: int = 65536,
    existing_cards: Sequence[Mapping[str, Any]] = (),
    max_depth: int = 7,
    max_nodes: int = 20,
    max_similarity: float = 0.75,
) -> list[dict[str, Any]]:
    """端到端调用 LLM 将单篇 PDF 研报（支持指定页码区间与跨库去重）蒸馏为 Seed Cards。"""
    pdf = Path(pdf_path)
    src = report_source or pdf.stem
    raw_text = extract_pdf_text(
        pdf,
        start_page=start_page,
        end_page=end_page,
        max_pages=max_pages if end_page is None else None,
    )
    return distill_text_with_llm(
        raw_text,
        llm_client,
        report_source=src,
        target_count=target_count,
        max_chars=max_chars,
        allow_min_k=allow_min_k,
        require_min_k_fields=require_min_k_fields,
        temperature=temperature,
        max_tokens=max_tokens,
        existing_cards=existing_cards,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_similarity=max_similarity,
    )


def _record_abs_ic(rec: Mapping[str, Any] | None) -> float:
    if rec is None:
        return 0.0
    m = rec.get("metrics") or {}
    val = m.get("o2o_rank_ic")
    if val is None:
        val = m.get("mean_rank_ic")
    try:
        return abs(float(val or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _index_tested_records_by_expr(
    tested_records: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """同时索引 `expr` 与 `metrics.tede_pruned_from`，确保 TEDE 精简过检的种子可被准确回溯。"""
    by_expr: dict[str, Mapping[str, Any]] = {}
    for rec in tested_records:
        keys: list[str] = []
        expr = str(rec.get("expr") or "").strip()
        if expr:
            keys.append(expr)
        orig = str((rec.get("metrics") or {}).get("tede_pruned_from") or "").strip()
        if orig and orig not in keys:
            keys.append(orig)
        rec_pass = bool(rec.get("passed"))
        rec_ic = _record_abs_ic(rec)
        for key in keys:
            prev = by_expr.get(key)
            if prev is None:
                by_expr[key] = rec
                continue
            prev_pass = bool(prev.get("passed"))
            if rec_pass and not prev_pass:
                by_expr[key] = rec
            elif rec_pass == prev_pass and rec_ic > _record_abs_ic(prev):
                by_expr[key] = rec
    return by_expr


def format_seed_context_for_prompt(
    cards: Sequence[Mapping[str, Any]],
    *,
    tested_records: Sequence[Mapping[str, Any]] = (),
    max_cards: int = 8,
) -> str:
    """生成智能排序且去噪的研报假设摘要：未测 > 高|O2O|反转线索 > 稀缺家族失败 > 普通失败 > G4冗余。"""
    if not cards:
        return ""

    by_expr = _index_tested_records_by_expr(tested_records)
    accepted_fam_counts: Counter[str] = Counter()
    for rec in tested_records:
        if not rec.get("passed"):
            continue
        m = rec.get("metrics") or {}
        fam = str(m.get("family") or "").strip()
        if not fam:
            try:
                fam = classify_factor_family(str(rec.get("expr") or ""))
            except ValueError:
                fam = ""
        if fam:
            accepted_fam_counts[fam] += 1

    pending: list[tuple[int, float, str, Mapping[str, Any], Mapping[str, Any] | None]] = []
    for card in cards:
        expr = str(card.get("expr") or "").strip()
        rec = by_expr.get(expr)
        if rec is not None and rec.get("passed"):
            continue
        sid = str(card.get("seed_id") or "")
        fam = str(card.get("family") or "").strip()
        if rec is None:
            tier_prio = 0
            abs_ic = 0.0
        else:
            abs_ic = _record_abs_ic(rec)
            reasons_txt = " ".join(str(x) for x in (rec.get("fail_reasons") or ()))
            has_g4 = "G4_corr" in reasons_txt
            if is_sign_inverted_record(rec):
                tier_prio = 1
            elif not has_g4 and accepted_fam_counts.get(fam, 0) <= 1:
                tier_prio = 2
            elif not has_g4:
                tier_prio = 3
            else:
                tier_prio = 4
        pending.append((tier_prio, -abs_ic, sid, card, rec))

    if not pending:
        return ""

    pending.sort(key=lambda item: (item[0], item[1], item[2]))
    lines = ["### Remaining Research Report Hypotheses (Untested / Prioritized Leads to Fix or Adapt)"]
    for _, _, sid, card, rec in pending[: int(max_cards)]:
        fam = str(card.get("family") or "-")
        hyp = str(card.get("hypothesis") or "-")
        note = str(card.get("dsl_approximation_note") or "").strip()
        if len(note) > 120:
            note = note[:117] + "..."
        if rec is None:
            status = "untested"
        else:
            m = rec.get("metrics") or {}
            raw_o2o = m.get("o2o_rank_ic")
            if raw_o2o is None:
                raw_o2o = m.get("mean_rank_ic")
            reasons = "; ".join(str(x) for x in (rec.get("fail_reasons") or ["fail"]))
            o2o_part = f"o2o={float(raw_o2o):+.4f}; " if raw_o2o is not None else ""
            status = f"FAIL({o2o_part}{reasons})"
        note_part = f" (Note: {note})" if note else ""
        lines.append(f"- `{sid}` [{fam} | {status}]: {hyp}{note_part}")
    return "\n".join(lines)


def summarize_seed_audit(
    seed_cards: Sequence[Mapping[str, Any]],
    trajectory_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """统计研报种子在某次挖掘实验中的过检率、TEDE精简、方向反转与冗余归因。"""
    by_expr = _index_tested_records_by_expr(trajectory_records)
    by_family: dict[str, dict[str, int]] = {}
    by_report: dict[str, dict[str, int]] = {}
    passed_seeds: list[dict[str, Any]] = []
    top_sign_inverted: list[dict[str, Any]] = []

    counts = {
        "total_seeds": len(seed_cards),
        "tested": 0,
        "untested": 0,
        "passed": 0,
        "core": 0,
        "satellite": 0,
        "tede_pruned": 0,
        "sign_inverted": 0,
        "g4_corr": 0,
        "other_fail": 0,
    }

    for card in seed_cards:
        sid = str(card.get("seed_id") or "")
        fam = str(card.get("family") or "unknown")
        rep = str(card.get("report_source") or "unknown")
        expr = str(card.get("expr") or "").strip()
        f_stat = by_family.setdefault(fam, {"total": 0, "passed": 0, "sign_inverted": 0, "untested": 0})
        r_stat = by_report.setdefault(rep, {"total": 0, "passed": 0, "sign_inverted": 0, "untested": 0})
        f_stat["total"] += 1
        r_stat["total"] += 1

        rec = by_expr.get(expr)
        if rec is None:
            counts["untested"] += 1
            f_stat["untested"] += 1
            r_stat["untested"] += 1
            continue

        counts["tested"] += 1
        m = rec.get("metrics") or {}
        if rec.get("passed"):
            counts["passed"] += 1
            f_stat["passed"] += 1
            r_stat["passed"] += 1
            tier = str(m.get("tier") or "")
            if tier == "CORE":
                counts["core"] += 1
            elif tier == "SATELLITE":
                counts["satellite"] += 1
            if m.get("tede_pruned_from"):
                counts["tede_pruned"] += 1
            passed_seeds.append(
                {
                    "seed_id": sid,
                    "family": fam,
                    "actual_family": str(m.get("family") or fam),
                    "report_source": rep,
                    "tier": tier,
                    "o2o_rank_ic": float(m.get("o2o_rank_ic") or 0.0),
                    "o2o_rank_icir": float(m.get("o2o_rank_icir") or 0.0),
                    "long_excess_ann_ret": float(m.get("long_excess_ann_ret") or 0.0),
                    "tede_pruned": bool(m.get("tede_pruned_from")),
                    "eval_expr": str(rec.get("expr") or expr),
                }
            )
            continue

        if is_sign_inverted_record(rec):
            counts["sign_inverted"] += 1
            f_stat["sign_inverted"] += 1
            r_stat["sign_inverted"] += 1
            top_sign_inverted.append(
                {
                    "seed_id": sid,
                    "family": fam,
                    "report_source": rep,
                    "o2o_rank_ic": float(m.get("o2o_rank_ic") or 0.0),
                    "o2o_rank_icir": float(m.get("o2o_rank_icir") or 0.0),
                    "expr": expr,
                }
            )
        elif any("G4_corr" in str(fr) for fr in (rec.get("fail_reasons") or ())):
            counts["g4_corr"] += 1
        else:
            counts["other_fail"] += 1

    passed_seeds.sort(key=lambda item: item["o2o_rank_ic"], reverse=True)
    top_sign_inverted.sort(key=lambda item: abs(item["o2o_rank_ic"]), reverse=True)
    return {
        "summary": counts,
        "by_family": by_family,
        "by_report": by_report,
        "passed_seeds": passed_seeds,
        "top_sign_inverted": top_sign_inverted,
    }


def format_seed_audit_markdown(audit: Mapping[str, Any]) -> str:
    """将种子实测归因摘要格式化为易读 Markdown 报告。"""
    s = audit["summary"]
    lines = [
        "# Pdf2Fac 研报种子归因审计报告",
        "",
        f"- **总种子**：`{s['total_seeds']}` | **已测**：`{s['tested']}` | **未测**：`{s['untested']}`",
        f"- **通过**：`{s['passed']}`（`CORE={s['core']}`, `SATELLITE={s['satellite']}`, 其中 TEDE 精简过检 `{s['tede_pruned']}` 条）",
        f"- **主要失败归因**：方向反转线索 `{s['sign_inverted']}` | 池内高相关 `G4_corr` `{s['g4_corr']}` | 其他失败 `{s['other_fail']}`",
        "",
        "## 按经济家族分布",
        "| 家族 | 总种子 | 通过 | 方向反转 | 未测 |",
        "|---|---:|---:|---:|---:|",
    ]
    for fam, st in sorted(audit["by_family"].items()):
        lines.append(f"| `{fam}` | {st['total']} | {st['passed']} | {st['sign_inverted']} | {st['untested']} |")

    lines.extend(
        [
            "",
            "## 按研报来源分布",
            "| 研报来源 | 总种子 | 通过 | 方向反转 |",
            "|---|---:|---:|---:|",
        ]
    )
    for rep, st in sorted(audit["by_report"].items()):
        lines.append(f"| {rep} | {st['total']} | {st['passed']} | {st['sign_inverted']} |")

    if audit["top_sign_inverted"]:
        lines.extend(["", "## 强方向反转高潜线索（按 |O2O RIC| 降序）"])
        for row in audit["top_sign_inverted"]:
            lines.append(
                f"- `{row['seed_id']}` [{row['family']}]: O2O=`{row['o2o_rank_ic']:+.4f}` "
                f"(ICIR `{row['o2o_rank_icir']:+.2f}`) | `{row['expr']}`"
            )
    return "\n".join(lines)


def _load_dsl_limits(
    config_path: str | Path | None,
    *,
    allow_min_k_flag: bool = False,
) -> tuple[bool, int, int, float]:
    """从配置 JSON 读取统一 DSL 复杂度与分钟算子开关限额；配置不存在时回退安全默认值。"""
    cfg_p = Path(config_path) if config_path else None
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if (cfg_p is not None and cfg_p.exists()) else {}
    dsl_cfg = cfg.get("dsl") or {}
    allow_mk = bool(dsl_cfg.get("allow_min_k", False)) or bool(allow_min_k_flag)
    max_depth = int(dsl_cfg.get("max_depth", 7))
    max_nodes = int(dsl_cfg.get("max_nodes", 20))
    max_sim = float(dsl_cfg.get("max_similarity", 0.75))
    return allow_mk, max_depth, max_nodes, max_sim


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AutoFactor Pdf2Fac Distillation & Validation Tool")
    parser.add_argument("--extract", default=None, help="Extract text from a local PDF file.")
    parser.add_argument("--page-range", default=None, help="1-based inclusive page range, e.g. 4-14 or 7.")
    parser.add_argument("--max-pages", type=int, default=None, help="Maximum pages to extract.")
    parser.add_argument("--backend", default="auto", choices=("auto", "osascript", "swift", "pdftotext"))
    parser.add_argument("--validate", default=None, help="Validate a seed_cards_v3.jsonl or .json file.")
    parser.add_argument("--distill", default=None, help="Distill a local PDF report into DSL seed cards via LLM.")
    parser.add_argument("--from-text", default=None, help="Distill an already-extracted UTF-8 report text file via LLM.")
    parser.add_argument("--report-source", default=None, help="Explicit report_source label for --distill.")
    parser.add_argument("--target-count", type=int, default=4, help="Target seed count for --distill.")
    parser.add_argument("--max-chars", type=int, default=24000, help="Max extracted characters sent to LLM.")
    parser.add_argument("--config", default="research/configs/auto_factor_v3_unified.json", help="Config JSON with llm/dsl settings.")
    parser.add_argument("--secrets", default=str(DEFAULT_SECRETS_PATH), help="Secrets env path for LLM.")
    parser.add_argument("--merge-into", default=None, help="Atomically merge --distill results into this JSONL/JSON.")
    parser.add_argument("--dry-run", action="store_true", help="Do not write --merge-into; print JSON preview only.")
    parser.add_argument("--audit-trajectory", default=None, help="Audit seed hit/fail attribution from trajectory.jsonl.")
    parser.add_argument("--seed-cards", default=None, help="Seed cards JSONL/JSON for --audit-trajectory.")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of Markdown for --audit-trajectory.")
    parser.add_argument("--allow-min-k", action="store_true", help="Allow min_k fields during validation/distill.")
    parser.add_argument("--require-min-k-fields", action="store_true", help="Require every seed card to reference >=1 min_k field.")
    args = parser.parse_args(argv)

    start_page: int | None = None
    end_page: int | None = None
    if args.page_range:
        start_page, end_page = parse_page_range(args.page_range)

    if args.extract:
        text = extract_pdf_text(
            args.extract,
            start_page=start_page,
            end_page=end_page,
            max_pages=args.max_pages,
            backend=args.backend,
        )
        print(text)
        return

    if args.validate:
        allow_mk, max_depth, max_nodes, max_sim = _load_dsl_limits(
            args.config,
            allow_min_k_flag=args.allow_min_k,
        )
        raw_cards = load_seed_cards(args.validate, validate=False)
        accepted, results = validate_seed_cards(
            raw_cards,
            allow_min_k=allow_mk,
            require_min_k_fields=args.require_min_k_fields,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_similarity=max_sim,
        )
        summary = {
            "total": len(results),
            "accepted": len(accepted),
            "failed": len(results) - len(accepted),
            "results": [
                {
                    "seed_id": r.seed_id,
                    "ok": r.ok,
                    "depth": r.depth,
                    "size": r.size,
                    "inferred_family": r.inferred_family,
                    "errors": list(r.errors),
                    "warnings": list(r.warnings),
                }
                for r in results
            ],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if len(accepted) != len(results):
            sys.exit(1)
        return

    if args.audit_trajectory:
        seed_path = Path(args.seed_cards) if args.seed_cards else DEFAULT_SEED_CARDS_PATH
        if not seed_path.exists():
            print(
                f"Seed cards file not found: {seed_path}. Please pass --seed-cards explicitly.",
                file=sys.stderr,
            )
            sys.exit(1)
        traj_path = Path(args.audit_trajectory)
        run_dir = traj_path.parent if traj_path.name == "trajectory.jsonl" else traj_path
        records = load_records(run_dir)
        cards = load_seed_cards(seed_path, validate=False)
        audit = summarize_seed_audit(cards, records)
        if args.json:
            print(json.dumps(audit, ensure_ascii=False, indent=2))
        else:
            print(format_seed_audit_markdown(audit))
        return

    if args.distill or args.from_text:
        from research.auto_factor.common.llm_client import LLMClient, resolve_llm_config

        cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).exists() else {}
        max_out_tokens = int((cfg.get("engine") or {}).get("max_output_tokens", 65536))
        allow_mk, max_depth, max_nodes, max_sim = _load_dsl_limits(
            args.config,
            allow_min_k_flag=args.allow_min_k,
        )

        existing: list[dict[str, Any]] = []
        if args.merge_into and Path(args.merge_into).exists():
            existing = load_seed_cards(
                args.merge_into,
                validate=True,
                allow_min_k=allow_mk,
                max_depth=max_depth,
                max_nodes=max_nodes,
                max_similarity=max_sim,
            )

        llm_cfg = resolve_llm_config(cfg.get("llm") or {}, secrets_path=args.secrets)
        client = LLMClient(llm_cfg, run_id="pdf_distill")
        if args.from_text:
            txt_path = Path(args.from_text)
            report_text = txt_path.read_text(encoding="utf-8")
            distilled = distill_text_with_llm(
                report_text,
                client,
                report_source=args.report_source or txt_path.stem,
                target_count=args.target_count,
                max_chars=args.max_chars,
                allow_min_k=allow_mk,
                require_min_k_fields=args.require_min_k_fields,
                max_tokens=max_out_tokens,
                existing_cards=existing,
                max_depth=max_depth,
                max_nodes=max_nodes,
                max_similarity=max_sim,
            )
        else:
            distilled = distill_pdf_with_llm(
                args.distill,
                client,
                report_source=args.report_source,
                target_count=args.target_count,
                start_page=start_page,
                end_page=end_page,
                max_pages=args.max_pages if args.max_pages is not None else 16,
                max_chars=args.max_chars,
                allow_min_k=allow_mk,
                require_min_k_fields=args.require_min_k_fields,
                max_tokens=max_out_tokens,
                existing_cards=existing,
                max_depth=max_depth,
                max_nodes=max_nodes,
                max_similarity=max_sim,
            )
        if args.merge_into and not args.dry_run and distilled:
            merged, _, _ = merge_seed_cards(
                existing,
                distilled,
                allow_min_k=allow_mk,
                require_min_k_fields=args.require_min_k_fields,
                max_depth=max_depth,
                max_nodes=max_nodes,
                max_similarity=max_sim,
            )
            save_seed_cards(args.merge_into, merged, allow_min_k=allow_mk)
        print(
            json.dumps(
                {
                    "distilled_accepted": len(distilled),
                    "existing_count": len(existing),
                    "merged_into": args.merge_into if (args.merge_into and not args.dry_run) else None,
                    "cards": distilled,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
