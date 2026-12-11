"""因子元信息与评测历史双表管理（JSONL 只读/原子写/校验/依赖联动）。

仅依赖 Python 标准库，支持在无重型算力包的轻量化环境下直接运行静态校验与台账管理。
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Collection

FACTORS_DIR = Path(__file__).resolve().parent
DEFAULT_FACTORS_PATH = FACTORS_DIR / "factors.jsonl"
DEFAULT_EVALS_PATH = FACTORS_DIR / "factor_evals.jsonl"
DEFAULT_DATASET_CATALOG_PATH = Path(os.environ.get("QUANT_DATA_META_CATALOG", "data/meta/dataset_catalog.json"))

VALID_ASSET_CLASSES = frozenset({"cn_stock", "cn_etf_macro", "cn_etf_sector"})
VALID_PARADIGMS = frozenset({"cross_section", "time_series", "bottom_up_sector"})
VALID_STATUSES = frozenset({"proposed", "testing", "active", "watch", "rejected", "retired"})
VALID_VERDICTS = frozenset({"pass", "watch", "fail"})

REQUIRED_FACTOR_FIELDS = (
    "factor_id",
    "version",
    "name_cn",
    "asset_class",
    "paradigm",
    "category",
    "formula",
    "expected_sign",
    "economic_logic",
    "entrypoint",
    "data_deps",
    "freq",
    "status",
    "created_at",
    "updated_at",
)

REQUIRED_EVAL_FIELDS = (
    "eval_id",
    "factor_id",
    "factor_version",
    "experiment",
    "run_at",
    "horizon",
    "splits",
    "verdict",
)


def _load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{lineno} invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{p}:{lineno} expected JSON object, got {type(obj).__name__}")
        rows.append(obj)
    return rows


def _write_jsonl_atomic(path: Path | str, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            tf.write(content)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, p)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def load_factors(path: Path | str = DEFAULT_FACTORS_PATH) -> list[dict[str, Any]]:
    """读取因子定义与生命周期主表。"""
    return _load_jsonl(path)


def load_evals(path: Path | str = DEFAULT_EVALS_PATH) -> list[dict[str, Any]]:
    """读取因子评测历史流水表。"""
    return _load_jsonl(path)


def _validate_factor_record(rec: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    fid = rec.get("factor_id", "<unknown>")
    for field in REQUIRED_FACTOR_FIELDS:
        if field not in rec:
            errs.append(f"factor({fid}): missing field '{field}'")
    if rec.get("asset_class") not in VALID_ASSET_CLASSES:
        errs.append(f"factor({fid}): invalid asset_class={rec.get('asset_class')!r}")
    if rec.get("paradigm") not in VALID_PARADIGMS:
        errs.append(f"factor({fid}): invalid paradigm={rec.get('paradigm')!r}")
    status = rec.get("status")
    if status not in VALID_STATUSES:
        errs.append(f"factor({fid}): invalid status={status!r}")
    if status != "proposed" and not rec.get("entrypoint"):
        errs.append(f"factor({fid}): non-proposed factor requires non-empty 'entrypoint'")
    deps = rec.get("data_deps")
    if not isinstance(deps, list) or not deps or not all(isinstance(d, str) and d for d in deps):
        errs.append(f"factor({fid}): 'data_deps' must be a non-empty list of strings")
    return errs


def _validate_eval_record(rec: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    eid = rec.get("eval_id", "<unknown>")
    for field in REQUIRED_EVAL_FIELDS:
        if field not in rec:
            errs.append(f"eval({eid}): missing field '{field}'")
    if rec.get("verdict") not in VALID_VERDICTS:
        errs.append(f"eval({eid}): invalid verdict={rec.get('verdict')!r}")
    if not isinstance(rec.get("splits"), dict):
        errs.append(f"eval({eid}): 'splits' must be an object")
    return errs


def upsert_factor(
    record: dict[str, Any],
    path: Path | str = DEFAULT_FACTORS_PATH,
) -> dict[str, Any]:
    """按 (factor_id, version) 原子写入或更新因子主表记录。"""
    errs = _validate_factor_record(record)
    if errs:
        raise ValueError("; ".join(errs))
    rows = load_factors(path)
    key = (record["factor_id"], record["version"])
    replaced = False
    for idx, existing in enumerate(rows):
        if (existing.get("factor_id"), existing.get("version")) == key:
            rows[idx] = record
            replaced = True
            break
    if not replaced:
        rows.append(record)
    _write_jsonl_atomic(path, rows)
    return record


def append_eval(
    record: dict[str, Any],
    path: Path | str = DEFAULT_EVALS_PATH,
) -> dict[str, Any]:
    """向评测流水表追加一条记录（strict append-only，拒绝重复 eval_id）。"""
    errs = _validate_eval_record(record)
    if errs:
        raise ValueError("; ".join(errs))
    p = Path(path)
    existing = load_evals(p)
    if any(r.get("eval_id") == record["eval_id"] for r in existing):
        raise ValueError(f"duplicate eval_id: {record['eval_id']}")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def check_dataset_deps(
    factors: list[dict[str, Any]],
    dataset_catalog_path: Path | str,
) -> dict[tuple[str, str], dict[str, Any]]:
    """对照 data/meta/dataset_catalog.json 检查每个因子的底层数据依赖与有效截止日。"""
    cat_path = Path(dataset_catalog_path)
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    datasets: dict[str, dict[str, Any]] = catalog.get("datasets", {})
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for f in factors:
        key = (str(f["factor_id"]), str(f["version"]))
        missing: list[str] = []
        stale: list[str] = []
        max_dates: list[str] = []
        for dep in f.get("data_deps", []):
            ds = datasets.get(dep)
            if ds is None or int(ds.get("files", 0)) == 0:
                missing.append(dep)
                continue
            if ds.get("status") == "stale":
                stale.append(dep)
            md = ds.get("max_date")
            if isinstance(md, str) and md and ds.get("status") != "snapshot":
                max_dates.append(md[:10])
        out[key] = {
            "missing": missing,
            "stale": stale,
            "effective_max_date": min(max_dates) if max_dates else None,
        }
    return out


def validate_catalog(
    factors_path: Path | str = DEFAULT_FACTORS_PATH,
    evals_path: Path | str = DEFAULT_EVALS_PATH,
    dataset_catalog_path: Path | str | None = None,
    registered_names: Collection[str] | None = None,
) -> list[str]:
    """校验因子主表、评测流水表、外键完整性、代码注册表与数据总账依赖。"""
    errors: list[str] = []
    factors = load_factors(factors_path)
    evals = load_evals(evals_path)

    factor_keys: set[tuple[str, str]] = set()
    non_proposed_ids: set[str] = set()
    for f in factors:
        errors.extend(_validate_factor_record(f))
        key = (str(f.get("factor_id")), str(f.get("version")))
        if key in factor_keys:
            errors.append(f"duplicate factor key: {key}")
        factor_keys.add(key)
        if f.get("status") != "proposed":
            non_proposed_ids.add(str(f.get("factor_id")))

    eval_ids: set[str] = set()
    for ev in evals:
        errors.extend(_validate_eval_record(ev))
        eid = str(ev.get("eval_id"))
        if eid in eval_ids:
            errors.append(f"duplicate eval_id: {eid}")
        eval_ids.add(eid)
        fkey = (str(ev.get("factor_id")), str(ev.get("factor_version")))
        if fkey not in factor_keys:
            errors.append(f"eval({eid}): references unknown factor {fkey}")

    for f in factors:
        leid = f.get("latest_eval_id")
        if leid and leid not in eval_ids:
            errors.append(f"factor({f.get('factor_id')}): latest_eval_id {leid!r} not found in evals")

    if registered_names is not None:
        reg_set = set(registered_names)
        missing_in_code = sorted(non_proposed_ids - reg_set)
        missing_in_table = sorted(reg_set - non_proposed_ids)
        if missing_in_code:
            errors.append(f"factors.jsonl not registered in code: {missing_in_code}")
        if missing_in_table:
            errors.append(f"code FACTOR_REGISTRY missing from factors.jsonl: {missing_in_table}")

    if dataset_catalog_path is not None and Path(dataset_catalog_path).exists():
        dep_report = check_dataset_deps(factors, dataset_catalog_path)
        for key, info in dep_report.items():
            if info["missing"]:
                errors.append(f"factor{key}: missing dataset deps {info['missing']}")

    return errors


def format_factor_table(
    factors: list[dict[str, Any]],
    evals: list[dict[str, Any]],
    dataset_catalog_path: Path | str | None = None,
) -> str:
    """格式化紧凑 ASCII 因子库总览表。"""
    eval_map = {e["eval_id"]: e for e in evals if "eval_id" in e}
    dep_info = (
        check_dataset_deps(factors, dataset_catalog_path)
        if dataset_catalog_path and Path(dataset_catalog_path).exists()
        else {}
    )
    lines = [
        f"Factor Store: {len(factors)} factors | {len(evals)} evals",
        f"{'Factor':<20} {'Ver':<4} {'Asset':<9} {'Freq':<9} {'Status':<9} {'ALL_RIC':>8} {'OOS_RIC':>8} {'LS_Shp':>7} {'Deps'}",
        "-" * 96,
    ]
    for f in factors:
        ev = eval_map.get(f.get("latest_eval_id") or "", {})
        splits = ev.get("splits") or {}
        all_ric = (splits.get("ALL") or {}).get("mean_rank_ic")
        oos_ric = (splits.get("OOS") or {}).get("mean_rank_ic")
        ls_shp = (splits.get("ALL") or {}).get("ls_sharpe")
        s_all = f"{all_ric:.4f}" if isinstance(all_ric, (int, float)) else "-"
        s_oos = f"{oos_ric:.4f}" if isinstance(oos_ric, (int, float)) else "-"
        s_shp = f"{ls_shp:.2f}" if isinstance(ls_shp, (int, float)) else "-"

        key = (str(f["factor_id"]), str(f["version"]))
        if key in dep_info:
            di = dep_info[key]
            if di["missing"]:
                dep_str = f"MISS({','.join(di['missing'])})"
            elif di["stale"]:
                dep_str = f"STALE({','.join(di['stale'])})"
            else:
                dep_str = f"ok(->{di['effective_max_date'] or '-'})"
        else:
            dep_str = ",".join(f.get("data_deps", []))

        lines.append(
            f"{f['factor_id']:<20} {f['version']:<4} {f['asset_class']:<9} {f['freq']:<9} "
            f"{f['status']:<9} {s_all:>8} {s_oos:>8} {s_shp:>7} {dep_str}"
        )
    return "\n".join(lines)


def scan_registered_factors_ast(factors_dir: Path | str = FACTORS_DIR) -> dict[str, str]:
    """用标准库 AST 静态扫描因子目录下的 `@register_factor` 定义，不导入第三方算力包。"""
    root = Path(factors_dir)
    found: dict[str, str] = {}
    if not root.exists():
        return found
    for py_path in sorted(root.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                is_reg = (
                    (isinstance(dec.func, ast.Name) and dec.func.id == "register_factor")
                    or (isinstance(dec.func, ast.Attribute) and dec.func.attr == "register_factor")
                )
                if not is_reg or not dec.args:
                    continue
                first = dec.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    found[first.value] = f"research.factors.{py_path.stem}:{node.name}"
    return found


def format_factor_detail(
    factor_id: str,
    factors: list[dict[str, Any]],
    evals: list[dict[str, Any]],
    dataset_catalog_path: Path | str | None = None,
) -> str:
    """格式化单个因子的全字段定义与全部历史评测轨迹。"""
    matched = [f for f in factors if f.get("factor_id") == factor_id]
    if not matched:
        raise KeyError(f"factor_id not found: {factor_id!r}")

    dep_info = (
        check_dataset_deps(matched, dataset_catalog_path)
        if dataset_catalog_path and Path(dataset_catalog_path).exists()
        else {}
    )
    lines: list[str] = []
    for f in matched:
        key = (str(f["factor_id"]), str(f["version"]))
        di = dep_info.get(key)
        if di is None:
            dep_str = ", ".join(f.get("data_deps", []))
        elif di["missing"]:
            dep_str = f"{', '.join(f.get('data_deps', []))} [MISSING: {di['missing']}]"
        elif di["stale"]:
            dep_str = f"{', '.join(f.get('data_deps', []))} [STALE: {di['stale']}]"
        else:
            dep_str = f"{', '.join(f.get('data_deps', []))} [ok -> {di['effective_max_date'] or '-'}]"

        lines.extend(
            [
                f"=== Factor Detail: {f['factor_id']} ({f['version']}) ===",
                f"Name CN     : {f.get('name_cn', '-')}",
                f"Class/Freq  : {f.get('asset_class')} / {f.get('paradigm')} / {f.get('category')} / {f.get('freq')}",
                f"Status      : {f.get('status')} ({f.get('status_reason') or '-'})",
                f"Formula     : {f.get('formula')}  [expected_sign={f.get('expected_sign')}]",
                f"Logic       : {f.get('economic_logic')}",
                f"Source Ref  : {f.get('source_ref') or '-'}",
                f"Entrypoint  : {f.get('entrypoint') or '-'}  params={json.dumps(f.get('params') or {}, ensure_ascii=False)}",
                f"Preprocess  : {f.get('preprocess_profile') or '-'}",
                f"Data Deps   : {dep_str}",
                f"Tags/Dates  : tags={f.get('tags') or []} | created={f.get('created_at')} | updated={f.get('updated_at')}",
            ]
        )

    f_evals = sorted(
        [e for e in evals if e.get("factor_id") == factor_id],
        key=lambda e: str(e.get("run_at") or ""),
    )
    lines.append(f"\n--- Evaluation History ({len(f_evals)} records) ---")
    if not f_evals:
        lines.append("  (no evaluation records yet)")
        return "\n".join(lines)

    for ev in f_evals:
        splits = ev.get("splits") or {}
        lines.append(
            f"* {ev.get('eval_id')} | ver={ev.get('factor_version')} | exp={ev.get('experiment')} | "
            f"verdict={ev.get('verdict')} | run_at={ev.get('run_at')}"
        )
        lines.append(
            f"  universe={ev.get('universe') or '-'} | preprocess={ev.get('preprocess') or '-'} | "
            f"horizon={ev.get('horizon')} | cutoff={ev.get('data_cutoff') or '-'} | dir={ev.get('direction_applied', '-')}"
        )
        for sname in ("ALL", "IS", "OOS"):
            sm = splits.get(sname)
            if not isinstance(sm, dict) or not sm:
                continue
            parts = [f"RankIC={sm['mean_rank_ic']:.4f}" if isinstance(sm.get("mean_rank_ic"), (int, float)) else None]
            if isinstance(sm.get("rank_icir"), (int, float)):
                parts.append(f"ICIR={sm['rank_icir']:.3f}")
            if isinstance(sm.get("long_excess_ann_ret"), (int, float)):
                parts.append(f"LongEx={sm['long_excess_ann_ret']*100:.2f}%")
            if isinstance(sm.get("short_excess_ann_ret"), (int, float)):
                parts.append(f"ShortEx={sm['short_excess_ann_ret']*100:.2f}%")
            if isinstance(sm.get("ls_sharpe"), (int, float)):
                parts.append(f"LSShp={sm['ls_sharpe']:.2f}")
            if isinstance(sm.get("ls_ann_ret"), (int, float)):
                parts.append(f"LSAnn={sm['ls_ann_ret']*100:.2f}%")
            if isinstance(sm.get("factor_autocorr"), (int, float)):
                parts.append(f"AutoC={sm['factor_autocorr']:.3f}")
            lines.append(f"    {sname:<3}: " + " | ".join(p for p in parts if p))
        if ev.get("ic_decay"):
            lines.append(f"  ic_decay={json.dumps(ev['ic_decay'], ensure_ascii=False)}")
        if ev.get("corr_with_active_top3"):
            lines.append(f"  corr_active_top3={json.dumps(ev['corr_with_active_top3'], ensure_ascii=False)}")
        if ev.get("notes"):
            lines.append(f"  notes={ev['notes']}")
    return "\n".join(lines)


def _matches_search(rec: dict[str, Any], keyword: str) -> bool:
    kw = keyword.strip().lower()
    if not kw:
        return True
    haystack_parts = [
        str(rec.get("factor_id") or ""),
        str(rec.get("name_cn") or ""),
        str(rec.get("formula") or ""),
        str(rec.get("economic_logic") or ""),
        str(rec.get("status_reason") or ""),
        str(rec.get("source_ref") or ""),
        " ".join(str(t) for t in (rec.get("tags") or [])),
    ]
    return kw in " ".join(haystack_parts).lower()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and validate factor store.")
    parser.add_argument("--factors-path", default=str(DEFAULT_FACTORS_PATH))
    parser.add_argument("--evals-path", default=str(DEFAULT_EVALS_PATH))
    parser.add_argument("--status", default=None, help="Filter rows by lifecycle status.")
    parser.add_argument("--asset", default=None, help="Filter rows by asset_class.")
    parser.add_argument("--category", default=None, help="Filter rows by category.")
    parser.add_argument("--search", default=None, help="Case-insensitive keyword filter across metadata fields.")
    parser.add_argument("--detail", default=None, help="Print full definition and eval history for one factor_id.")
    parser.add_argument(
        "--dataset-catalog",
        default=str(DEFAULT_DATASET_CATALOG_PATH) if DEFAULT_DATASET_CATALOG_PATH.exists() else None,
        help="Optional path to data/meta/dataset_catalog.json.",
    )
    parser.add_argument("--check", action="store_true", help="Exit 1 if validation fails.")
    parser.add_argument("--no-ast-check", action="store_true", help="Skip AST registry alignment check during --check.")
    args = parser.parse_args()

    factors = load_factors(args.factors_path)
    evals = load_evals(args.evals_path)

    if args.detail:
        try:
            print(format_factor_detail(args.detail, factors, evals, dataset_catalog_path=args.dataset_catalog))
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
    else:
        filtered = factors
        if args.status:
            filtered = [f for f in filtered if f.get("status") == args.status]
        if args.asset:
            filtered = [f for f in filtered if f.get("asset_class") == args.asset]
        if args.category:
            filtered = [f for f in filtered if f.get("category") == args.category]
        if args.search:
            filtered = [f for f in filtered if _matches_search(f, args.search)]
        print(format_factor_table(filtered, evals, dataset_catalog_path=args.dataset_catalog))

    if args.check:
        reg_names: Collection[str] | None = None
        if not args.no_ast_check and Path(args.factors_path).resolve() == DEFAULT_FACTORS_PATH.resolve():
            reg_names = scan_registered_factors_ast(FACTORS_DIR).keys()
        errs = validate_catalog(
            factors_path=args.factors_path,
            evals_path=args.evals_path,
            dataset_catalog_path=args.dataset_catalog,
            registered_names=reg_names,
        )
        if errs:
            print("\nValidation FAILED:", file=sys.stderr)
            for err in errs:
                print(f"  - {err}", file=sys.stderr)
            sys.exit(1)
        print("\nValidation OK (0 errors).")


if __name__ == "__main__":
    main()
