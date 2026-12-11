#!/usr/bin/env python3
"""Offline unit tests for data_pipeline/merge_delta_duckdb.py."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data_pipeline import merge_delta_duckdb as mdd  # noqa: E402


def write_parquet(path: Path, sql_select: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        con.execute(f"COPY ({sql_select}) TO '{path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    finally:
        con.close()


def write_bundle_manifest(bundle: Path, records: list[dict]) -> None:
    meta = bundle / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    (meta / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_schema_files(meta_root: Path) -> None:
    meta_root.mkdir(parents=True, exist_ok=True)
    kline_fields = [
        {"field_path": c}
        for c in ("market", "code", "date", "open", "high", "low", "close", "amount", "volume")
    ]
    adj_fields = [{"field_path": c} for c in ("symbol", "date", "factor", "bs_code", "source")]
    dir_fields = [{"field_path": c} for c in ("order_book_id", "symbol", "name", "market", "type")]
    (meta_root / "schema_min_k.json").write_text(json.dumps({"fields": kline_fields}), encoding="utf-8")
    (meta_root / "schema_day_k.json").write_text(json.dumps({"fields": kline_fields}), encoding="utf-8")
    (meta_root / "schema_stock_adj_factor.json").write_text(json.dumps({"fields": adj_fields}), encoding="utf-8")
    (meta_root / "schema_stock_directory.json").write_text(json.dumps({"fields": dir_fields}), encoding="utf-8")


def run_merge(bundle: Path, raw_root: Path, meta_root: Path, dry_run: bool = False) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        "-m",
        "data_pipeline.merge_delta_duckdb",
        "--bundle",
        str(bundle),
        "--raw-root",
        str(raw_root),
        "--meta-root",
        str(meta_root),
    ]
    if dry_run:
        cmd.append("--dry-run")
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


class MergeDeltaTests(unittest.TestCase):
    def _setup_lake(self, root: Path) -> tuple[Path, Path]:
        raw_root = root / "data" / "raw"
        meta_root = root / "data" / "meta"
        write_schema_files(meta_root)

        write_parquet(
            raw_root / "min_k" / "min_k_2026-12_SH.parquet",
            """
            SELECT 'SH'::VARCHAR AS market, '600000'::VARCHAR AS code, '2026-12-01 09:31:00'::VARCHAR AS date,
                   10000::BIGINT AS open, 10200::BIGINT AS high, 9900::BIGINT AS low, 10100::BIGINT AS close,
                   100000::BIGINT AS amount, 1000::BIGINT AS volume
            """,
        )
        write_parquet(
            raw_root / "day_k" / "day_k_2026.parquet",
            """
            SELECT 'SH'::VARCHAR AS market, '600000'::VARCHAR AS code, '2026-12-01 00:00:00'::VARCHAR AS date,
                   10000::BIGINT AS open, 10200::BIGINT AS high, 9900::BIGINT AS low, 10100::BIGINT AS close,
                   100000::BIGINT AS amount, 1000::BIGINT AS volume
            """,
        )
        write_parquet(
            raw_root / "stock_adj_factor" / "stock_adj_factor_2026.parquet",
            """
            SELECT '600000.SH'::VARCHAR AS symbol, '2026-10-30'::VARCHAR AS date,
                   1.5::DOUBLE AS factor, 'sh.600000'::VARCHAR AS bs_code, 'corp_action_feed'::VARCHAR AS source
            """,
        )
        old_dir = raw_root / "stock_directory" / "stock_directory_2026-12-02.parquet"
        write_parquet(
            old_dir,
            """
            SELECT '600000.XSHG'::VARCHAR AS order_book_id, '600000.SH'::VARCHAR AS symbol,
                   '浦发银行'::VARCHAR AS name, 'SH'::VARCHAR AS market, 'CS'::VARCHAR AS type
            """,
        )
        (meta_root / "manifest.jsonl").write_text(
            json.dumps(
                {
                    "dataset": "stock_directory",
                    "file": "stock_directory/stock_directory_2026-12-02.parquet",
                    "rows": 1,
                    "bytes": old_dir.stat().st_size,
                    "status": "done",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return raw_root, meta_root

    def _make_valid_bundle(self, bundle: Path) -> None:
        min_delta = bundle / "raw" / "min_k" / "min_k_delta_2026-12-02_2026-12-04_SH.parquet"
        write_parquet(
            min_delta,
            """
            SELECT 'SH'::VARCHAR AS market, '600000'::VARCHAR AS code, '2026-12-01 09:31:00'::VARCHAR AS date,
                   10000::BIGINT AS open, 10200::BIGINT AS high, 9900::BIGINT AS low, 99999::BIGINT AS close,
                   100000::BIGINT AS amount, 1000::BIGINT AS volume
            UNION ALL
            SELECT 'SH', '600000', '2026-12-04 09:31:00', 10100, 10300, 10050, 10250, 120000, 1100
            """,
        )
        day_delta = bundle / "raw" / "day_k" / "day_k_delta_2026-12-02_2026-12-04.parquet"
        write_parquet(
            day_delta,
            """
            SELECT 'SH'::VARCHAR AS market, '600000'::VARCHAR AS code, '2026-12-04 00:00:00'::VARCHAR AS date,
                   10100::BIGINT AS open, 10300::BIGINT AS high, 10050::BIGINT AS low, 10250::BIGINT AS close,
                   120000::BIGINT AS amount, 1100::BIGINT AS volume
            """,
        )
        adj_delta = bundle / "raw" / "stock_adj_factor" / "stock_adj_factor_delta_2026-11-01_2026-12-04.parquet"
        write_parquet(
            adj_delta,
            """
            SELECT '600000.SH'::VARCHAR AS symbol, '2026-11-01'::VARCHAR AS date,
                   1.51::DOUBLE AS factor, 'sh.600000'::VARCHAR AS bs_code, 'corp_action_feed'::VARCHAR AS source
            """,
        )
        new_dir = bundle / "raw" / "stock_directory" / "stock_directory_2026-12-06.parquet"
        write_parquet(
            new_dir,
            """
            SELECT '600000.XSHG'::VARCHAR AS order_book_id, '600000.SH'::VARCHAR AS symbol,
                   '浦发银行'::VARCHAR AS name, 'SH'::VARCHAR AS market, 'CS'::VARCHAR AS type
            UNION ALL
            SELECT '000001.XSHE', '000001.SZ', '平安银行', 'SZ', 'CS'
            """,
        )
        write_bundle_manifest(
            bundle,
            [
                {
                    "dataset": "stock_directory",
                    "file": "stock_directory\\stock_directory_2026-12-06.parquet",
                    "rows": 2,
                    "bytes": new_dir.stat().st_size,
                    "status": "done",
                },
                {
                    "dataset": "min_k",
                    "file": "min_k\\min_k_delta_2026-12-02_2026-12-04_SH.parquet",
                    "min_date": "2026-12-01 09:31:00",
                    "max_date": "2026-12-04 09:31:00",
                    "rows": 2,
                    "bytes": min_delta.stat().st_size,
                    "status": "done",
                },
                {
                    "dataset": "day_k",
                    "file": "day_k\\day_k_delta_2026-12-02_2026-12-04.parquet",
                    "min_date": "2026-12-04 00:00:00",
                    "max_date": "2026-12-04 00:00:00",
                    "rows": 1,
                    "bytes": day_delta.stat().st_size,
                    "status": "done",
                },
                {
                    "dataset": "stock_adj_factor",
                    "file": "stock_adj_factor\\stock_adj_factor_delta_2026-11-01_2026-12-04.parquet",
                    "min_date": "2026-11-01",
                    "max_date": "2026-11-01",
                    "rows": 1,
                    "bytes": adj_delta.stat().st_size,
                    "status": "done",
                },
            ],
        )

    def test_merge_idempotency_history_immutability_and_snapshot_archive(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_root, meta_root = self._setup_lake(root)
            bundle = root / "bundle"
            self._make_valid_bundle(bundle)

            res = run_merge(bundle, raw_root, meta_root)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)

            # Verify historical close=10100 in min_k was NOT overwritten by bundle close=99999
            con = duckdb.connect()
            try:
                rows = con.execute(
                    f"SELECT date, close FROM read_parquet('{(raw_root / 'min_k/min_k_2026-12_SH.parquet').as_posix()}') ORDER BY date"
                ).fetchall()
            finally:
                con.close()
            self.assertEqual(rows, [("2026-12-01 09:31:00", 10100), ("2026-12-04 09:31:00", 10250)])

            # Verify 0644 permissions & backup & stock_directory archival
            for p in (
                raw_root / "min_k/min_k_2026-12_SH.parquet",
                raw_root / "day_k/day_k_2026.parquet",
                raw_root / "stock_adj_factor/stock_adj_factor_2026.parquet",
                raw_root / "stock_directory/stock_directory_2026-12-06.parquet",
            ):
                self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644)

            self.assertTrue((root / "data/archive/stock_directory/stock_directory_2026-12-02.parquet").is_file())
            self.assertFalse((raw_root / "stock_directory/stock_directory_2026-12-02.parquet").exists())
            archive_lines = [
                json.loads(x)
                for x in (meta_root / "manifest_archive.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            self.assertEqual(len(archive_lines), 1)
            self.assertEqual(archive_lines[0]["file"], "stock_directory/stock_directory_2026-12-02.parquet")

            status = json.loads((meta_root / "import_status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["post_manifest_check"], "passed")
            for plan in status["plans"]:
                self.assertEqual(plan["qa"]["checks"], "passed")

            # Verify backup exists
            backups = list((root / "data" / "backup").glob("import_*/min_k/min_k_2026-12_SH.parquet"))
            self.assertEqual(len(backups), 1)

            # Verify idempotent second run (time-series skip-no-new-rows; sha256 unchanged)
            min_hash_before = mdd.sha256_file(raw_root / "min_k/min_k_2026-12_SH.parquet")
            res2 = run_merge(bundle, raw_root, meta_root)
            self.assertEqual(res2.returncode, 0, msg=res2.stdout + res2.stderr)
            self.assertEqual(mdd.sha256_file(raw_root / "min_k/min_k_2026-12_SH.parquet"), min_hash_before)
            status2 = json.loads((meta_root / "import_status.json").read_text(encoding="utf-8"))
            ts_actions = [p["action"] for p in status2["plans"] if p["dataset"] != "stock_directory"]
            self.assertEqual(ts_actions, ["skip-no-new-rows", "skip-no-new-rows", "skip-no-new-rows"])

    def test_dirty_bundles_rejected_without_corrupting_target(self):
        cases = [
            (
                "duplicate_keys",
                """
                SELECT 'SH'::VARCHAR AS market, '600000'::VARCHAR AS code, '2026-12-04 09:31:00'::VARCHAR AS date,
                       10000::BIGINT AS open, 10200::BIGINT AS high, 9900::BIGINT AS low, 10100::BIGINT AS close,
                       100000::BIGINT AS amount, 1000::BIGINT AS volume
                UNION ALL
                SELECT 'SH', '600000', '2026-12-04 09:31:00', 10000, 10200, 9900, 10100, 100000, 1000
                """,
            ),
            (
                "partition_violation_month",
                """
                SELECT 'SH'::VARCHAR AS market, '600000'::VARCHAR AS code, '2026-11-30 15:00:00'::VARCHAR AS date,
                       10000::BIGINT AS open, 10200::BIGINT AS high, 9900::BIGINT AS low, 10100::BIGINT AS close,
                       100000::BIGINT AS amount, 1000::BIGINT AS volume
                """,
            ),
            (
                "partition_violation_market",
                """
                SELECT 'SZ'::VARCHAR AS market, '600000'::VARCHAR AS code, '2026-12-04 09:31:00'::VARCHAR AS date,
                       10000::BIGINT AS open, 10200::BIGINT AS high, 9900::BIGINT AS low, 10100::BIGINT AS close,
                       100000::BIGINT AS amount, 1000::BIGINT AS volume
                """,
            ),
            (
                "null_primary_key",
                """
                SELECT 'SH'::VARCHAR AS market, NULL::VARCHAR AS code, '2026-12-04 09:31:00'::VARCHAR AS date,
                       10000::BIGINT AS open, 10200::BIGINT AS high, 9900::BIGINT AS low, 10100::BIGINT AS close,
                       100000::BIGINT AS amount, 1000::BIGINT AS volume
                """,
            ),
            (
                "schema_mismatch",
                """
                SELECT 'SH'::VARCHAR AS market, '600000'::VARCHAR AS code, '2026-12-04 09:31:00'::VARCHAR AS date,
                       10000::BIGINT AS open, 10200::BIGINT AS high, 9900::BIGINT AS low, 10100::BIGINT AS close,
                       100000::BIGINT AS amount
                """,
            ),
        ]
        for name, sql in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                raw_root, meta_root = self._setup_lake(root)
                target = raw_root / "min_k/min_k_2026-12_SH.parquet"
                before_hash = mdd.sha256_file(target)

                bundle = root / "bundle"
                src = bundle / "raw" / "min_k" / "min_k_delta_2026-12-04_2026-12-04_SH.parquet"
                write_parquet(src, sql)
                write_bundle_manifest(
                    bundle,
                    [
                        {
                            "dataset": "min_k",
                            "file": "min_k/min_k_delta_2026-12-04_2026-12-04_SH.parquet",
                            "min_date": "2026-12-04 09:31:00",
                            "max_date": "2026-12-04 09:31:00",
                            "status": "done",
                        }
                    ],
                )
                res = run_merge(bundle, raw_root, meta_root)
                self.assertNotEqual(res.returncode, 0, msg=f"{name} should fail")
                self.assertEqual(mdd.sha256_file(target), before_hash)
                leftovers = [p for p in target.parent.iterdir() if p.name.endswith(".tmp.parquet")]
                self.assertEqual(leftovers, [])

    def test_stock_directory_failure_preserves_existing_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_root, meta_root = self._setup_lake(root)
            old_snap = raw_root / "stock_directory/stock_directory_2026-12-02.parquet"
            old_hash = mdd.sha256_file(old_snap)

            bundle = root / "bundle"
            bad_snap = bundle / "raw" / "stock_directory" / "stock_directory_2026-12-06.parquet"
            write_parquet(
                bad_snap,
                """
                SELECT '600000.XSHG'::VARCHAR AS order_book_id, 'DUP.SH'::VARCHAR AS symbol,
                       'A'::VARCHAR AS name, 'SH'::VARCHAR AS market, 'CS'::VARCHAR AS type
                UNION ALL
                SELECT '600001.XSHG', 'DUP.SH', 'B', 'SH', 'CS'
                """,
            )
            write_bundle_manifest(
                bundle,
                [
                    {
                        "dataset": "stock_directory",
                        "file": "stock_directory/stock_directory_2026-12-06.parquet",
                        "rows": 2,
                        "status": "done",
                    }
                ],
            )
            res = run_merge(bundle, raw_root, meta_root)
            self.assertNotEqual(res.returncode, 0)
            self.assertTrue(old_snap.is_file())
            self.assertEqual(mdd.sha256_file(old_snap), old_hash)
            self.assertFalse((raw_root / "stock_directory/stock_directory_2026-12-06.parquet").exists())


class EtfAndCalendarMergeTests(unittest.TestCase):
    def test_etf_min5_k_initial_delta_idempotency_and_partition_reject(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_root = root / "data" / "raw"
            meta_root = root / "data" / "meta"
            write_schema_files(meta_root)
            kline_fields = [
                {"field_path": c}
                for c in ("market", "code", "date", "open", "high", "low", "close", "amount", "volume")
            ]
            (meta_root / "schema_etf_min5_k.json").write_text(
                json.dumps({"fields": kline_fields}), encoding="utf-8"
            )

            # 1. Initial month file import
            b1 = root / "bundle1"
            f1 = b1 / "raw" / "etf_min5_k" / "etf_min5_k_2026-12_SH.parquet"
            write_parquet(
                f1,
                """
                SELECT 'SH'::VARCHAR AS market, '510300'::VARCHAR AS code, '2026-12-01 09:35:00'::VARCHAR AS date,
                       4100::BIGINT AS open, 4120::BIGINT AS high, 4090::BIGINT AS low, 4110::BIGINT AS close,
                       1000000::BIGINT AS amount, 2400::BIGINT AS volume
                """,
            )
            write_bundle_manifest(
                b1,
                [
                    {
                        "dataset": "etf_min5_k",
                        "file": "etf_min5_k/etf_min5_k_2026-12_SH.parquet",
                        "min_date": "2026-12-01 09:35:00",
                        "max_date": "2026-12-01 09:35:00",
                        "rows": 1,
                        "status": "done",
                    }
                ],
            )
            res1 = run_merge(b1, raw_root, meta_root)
            self.assertEqual(res1.returncode, 0, msg=res1.stdout + res1.stderr)
            target = raw_root / "etf_min5_k" / "etf_min5_k_2026-12_SH.parquet"
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o644)

            # 2. Delta file routed to same month file + idempotent rerun
            b2 = root / "bundle2"
            f2 = b2 / "raw" / "etf_min5_k" / "etf_min5_k_delta_2026-12-02_2026-12-04_SH.parquet"
            write_parquet(
                f2,
                """
                SELECT 'SH'::VARCHAR AS market, '510300'::VARCHAR AS code, '2026-12-04 09:35:00'::VARCHAR AS date,
                       4150::BIGINT AS open, 4160::BIGINT AS high, 4140::BIGINT AS low, 4155::BIGINT AS close,
                       2000000::BIGINT AS amount, 4800::BIGINT AS volume
                """,
            )
            write_bundle_manifest(
                b2,
                [
                    {
                        "dataset": "etf_min5_k",
                        "file": "etf_min5_k/etf_min5_k_delta_2026-12-02_2026-12-04_SH.parquet",
                        "min_date": "2026-12-04 09:35:00",
                        "max_date": "2026-12-04 09:35:00",
                        "rows": 1,
                        "status": "done",
                    }
                ],
            )
            res2 = run_merge(b2, raw_root, meta_root)
            self.assertEqual(res2.returncode, 0, msg=res2.stdout + res2.stderr)
            h_before = mdd.sha256_file(target)
            res2_again = run_merge(b2, raw_root, meta_root)
            self.assertEqual(res2_again.returncode, 0, msg=res2_again.stdout + res2_again.stderr)
            self.assertEqual(mdd.sha256_file(target), h_before)

            # 3. Partition violation (SZ code in SH file) must be rejected
            b3 = root / "bundle3"
            f3 = b3 / "raw" / "etf_min5_k" / "etf_min5_k_delta_2026-12-05_2026-12-05_SH.parquet"
            write_parquet(
                f3,
                """
                SELECT 'SZ'::VARCHAR AS market, '159915'::VARCHAR AS code, '2026-12-05 09:35:00'::VARCHAR AS date,
                       2000::BIGINT AS open, 2010::BIGINT AS high, 1990::BIGINT AS low, 2005::BIGINT AS close,
                       500000::BIGINT AS amount, 2500::BIGINT AS volume
                """,
            )
            write_bundle_manifest(
                b3,
                [
                    {
                        "dataset": "etf_min5_k",
                        "file": "etf_min5_k/etf_min5_k_delta_2026-12-05_2026-12-05_SH.parquet",
                        "min_date": "2026-12-05 09:35:00",
                        "max_date": "2026-12-05 09:35:00",
                        "rows": 1,
                        "status": "done",
                    }
                ],
            )
            res3 = run_merge(b3, raw_root, meta_root)
            self.assertNotEqual(res3.returncode, 0)
            self.assertEqual(mdd.sha256_file(target), h_before)

    def test_suspend_and_trade_calendar_merge_and_reject(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_root = root / "data" / "raw"
            meta_root = root / "data" / "meta"
            meta_root.mkdir(parents=True, exist_ok=True)

            # Existing suspend & trade calendar
            write_parquet(
                raw_root / "stock_suspend_calendar" / "stock_suspend_calendar.parquet",
                """
                SELECT '2026-10-08'::VARCHAR AS date, '000016.SZ'::VARCHAR AS symbol,
                       'sz.000016'::VARCHAR AS bs_code, 'A'::VARCHAR AS name, 'corp_action_feed'::VARCHAR AS source
                """,
            )
            old_tc = raw_root / "trade_calendar" / "trade_calendar.parquet"
            write_parquet(
                old_tc,
                """
                SELECT 'cn'::VARCHAR AS market, '2026-12-04'::VARCHAR AS date, 1::BIGINT AS is_trading_day,
                       '2026-12-03'::VARCHAR AS prev_trade_date, '2026-12-07'::VARCHAR AS next_trade_date,
                       NULL::BIGINT AS session_half_day, NULL::VARCHAR AS reason, 'market_feed'::VARCHAR AS source
                """,
            )

            bundle = root / "bundle"
            sc_src = bundle / "raw" / "stock_suspend_calendar" / "stock_suspend_calendar_delta_2026-10-08_2026-10-09.parquet"
            write_parquet(
                sc_src,
                """
                SELECT '2026-10-08'::VARCHAR AS date, '000016.SZ'::VARCHAR AS symbol,
                       'sz.000016'::VARCHAR AS bs_code, 'CHANGED'::VARCHAR AS name, 'corp_action_feed'::VARCHAR AS source
                UNION ALL
                SELECT '2026-10-09', '000582.SZ', 'sz.000582', 'B', 'corp_action_feed'
                """,
            )
            tc_src = bundle / "raw" / "trade_calendar" / "trade_calendar.parquet"
            write_parquet(
                tc_src,
                """
                SELECT 'cn'::VARCHAR AS market, '2026-12-04'::VARCHAR AS date, 1::BIGINT AS is_trading_day,
                       '2026-12-03'::VARCHAR AS prev_trade_date, '2026-12-07'::VARCHAR AS next_trade_date,
                       NULL::BIGINT AS session_half_day, NULL::VARCHAR AS reason, 'market_feed'::VARCHAR AS source
                UNION ALL
                SELECT 'cn', '2026-12-07', 1, '2026-12-04', '2026-12-08', NULL, NULL, 'market_feed'
                """,
            )
            write_bundle_manifest(
                bundle,
                [
                    {
                        "dataset": "stock_suspend_calendar",
                        "file": "stock_suspend_calendar/stock_suspend_calendar_delta_2026-10-08_2026-10-09.parquet",
                        "rows": 2,
                        "status": "done",
                    },
                    {
                        "dataset": "trade_calendar",
                        "file": "trade_calendar/trade_calendar.parquet",
                        "rows": 2,
                        "status": "done",
                    },
                ],
            )
            res = run_merge(bundle, raw_root, meta_root)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)

            con = duckdb.connect()
            try:
                sc_rows = con.execute(
                    f"SELECT date, symbol, name FROM read_parquet('{(raw_root / 'stock_suspend_calendar/stock_suspend_calendar.parquet').as_posix()}') ORDER BY date, symbol"
                ).fetchall()
                tc_cnt = con.execute(f"SELECT count(*) FROM read_parquet('{old_tc.as_posix()}')").fetchone()[0]
            finally:
                con.close()
            self.assertEqual(sc_rows, [("2026-10-08", "000016.SZ", "A"), ("2026-10-09", "000582.SZ", "B")])
            self.assertEqual(tc_cnt, 2)

            # Duplicate (market, date) in trade_calendar must fail & preserve old file
            old_tc_hash = mdd.sha256_file(old_tc)
            bad_tc_bundle = root / "bad_tc"
            bad_tc = bad_tc_bundle / "raw" / "trade_calendar" / "trade_calendar.parquet"
            write_parquet(
                bad_tc,
                """
                SELECT 'cn'::VARCHAR AS market, '2026-12-04'::VARCHAR AS date, 1::BIGINT AS is_trading_day,
                       '2026-12-03'::VARCHAR AS prev_trade_date, '2026-12-07'::VARCHAR AS next_trade_date,
                       NULL::BIGINT AS session_half_day, NULL::VARCHAR AS reason, 'market_feed'::VARCHAR AS source
                UNION ALL
                SELECT 'cn', '2026-12-04', 1, '2026-12-03', '2026-12-07', NULL, NULL, 'market_feed'
                """,
            )
            write_bundle_manifest(
                bad_tc_bundle,
                [{"dataset": "trade_calendar", "file": "trade_calendar/trade_calendar.parquet", "rows": 2, "status": "done"}],
            )
            bad_res = run_merge(bad_tc_bundle, raw_root, meta_root)
            self.assertNotEqual(bad_res.returncode, 0)
            self.assertEqual(mdd.sha256_file(old_tc), old_tc_hash)

    def test_merge_new_fundamentals_yearly_single_and_snapshots(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_root = root / "data" / "raw"
            meta_root = root / "data" / "meta"
            meta_root.mkdir(parents=True, exist_ok=True)
            bundle = root / "bundle"
            bundle_meta = bundle / "meta"
            bundle_meta.mkdir(parents=True, exist_ok=True)

            val_cols = [
                "symbol", "date", "close", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm",
                "is_st", "tradestatus", "turn", "bs_code", "source",
            ]
            (bundle_meta / "schema_valuation_daily.json").write_text(
                json.dumps({"fields": [{"field_path": c} for c in val_cols]}), encoding="utf-8"
            )
            (bundle_meta / "schema_index_map.json").write_text(
                json.dumps({"fields": [{"field_path": c} for c in ("code", "name", "exchange", "source")]}),
                encoding="utf-8",
            )
            (bundle_meta / "schema_index_membership.json").write_text(
                json.dumps({"fields": [{"field_path": c} for c in ("index_code", "effective_date", "member", "source")]}),
                encoding="utf-8",
            )

            write_parquet(
                bundle / "raw" / "valuation_daily" / "valuation_daily_2026.parquet",
                """
                SELECT '600000.SH'::VARCHAR AS symbol, '2026-10-29'::VARCHAR AS date,
                       10.0::DOUBLE AS close, 5.0::DOUBLE AS pe_ttm, 0.5::DOUBLE AS pb_mrq,
                       1.0::DOUBLE AS ps_ttm, 2.0::DOUBLE AS pcf_ncf_ttm, 0::BIGINT AS is_st,
                       1::BIGINT AS tradestatus, 0.8::DOUBLE AS turn, 'sh.600000'::VARCHAR AS bs_code,
                       'corp_action_feed'::VARCHAR AS source
                """,
            )
            write_parquet(
                bundle / "raw" / "financial_balance" / "financial_balance_2026.parquet",
                """
                SELECT '600000.SH'::VARCHAR AS symbol, '2026-08-28'::VARCHAR AS date,
                       '2026-06-30'::VARCHAR AS end_date, 0::BIGINT AS if_adjusted,
                       '600000.XSHG'::VARCHAR AS order_book_id, 1000.0::DOUBLE AS total_assets,
                       'market_feed'::VARCHAR AS source
                """,
            )
            write_parquet(
                bundle / "raw" / "index_daily" / "index_daily.parquet",
                """
                SELECT 'sh000300'::VARCHAR AS symbol, '2026-10-30'::VARCHAR AS date,
                       4000.0::DOUBLE AS open, 4050.0::DOUBLE AS high, 3990.0::DOUBLE AS low,
                       4020.0::DOUBLE AS close, 100.0::DOUBLE AS volume, 200.0::DOUBLE AS amount,
                       'index_feed'::VARCHAR AS source
                """,
            )
            write_parquet(
                bundle / "raw" / "hsgt_daily" / "hsgt_daily.parquet",
                """
                SELECT '北向资金'::VARCHAR AS channel, '2026-10-30'::VARCHAR AS date,
                       10.0::DOUBLE AS net_buy, 'flow_feed'::VARCHAR AS source
                """,
            )
            write_parquet(
                bundle / "raw" / "margin_daily" / "margin_daily.parquet",
                """
                SELECT 'SSE'::VARCHAR AS exchange, '2026-09-07'::VARCHAR AS date,
                       8000.0::DOUBLE AS rzye, 'margin_feed'::VARCHAR AS source
                """,
            )
            write_parquet(
                bundle / "raw" / "index_map" / "index_map.parquet",
                """
                SELECT 'sh000300'::VARCHAR AS code, '沪深300'::VARCHAR AS name,
                       'SH'::VARCHAR AS exchange, 'index_feed'::VARCHAR AS source
                """,
            )
            write_parquet(
                bundle / "raw" / "index_membership" / "index_membership.parquet",
                """
                SELECT '000300.XSHG'::VARCHAR AS index_code, '2026-06-15'::VARCHAR AS effective_date,
                       '600000.XSHG'::VARCHAR AS member, 'market_feed'::VARCHAR AS source
                """,
            )
            write_bundle_manifest(
                bundle,
                [
                    {"dataset": "valuation_daily", "file": "valuation_daily/valuation_daily_2026.parquet", "min_date": "2026-10-29", "rows": 1, "status": "done"},
                    {"dataset": "financial_balance", "file": "financial_balance/financial_balance_2026.parquet", "min_date": "2026-08-28", "rows": 1, "status": "done"},
                    {"dataset": "index_daily", "file": "index_daily/index_daily.parquet", "min_date": "2026-10-30", "rows": 1, "status": "done"},
                    {"dataset": "hsgt_daily", "file": "hsgt_daily/hsgt_daily.parquet", "min_date": "2026-10-30", "rows": 1, "status": "done"},
                    {"dataset": "margin_daily", "file": "margin_daily/margin_daily.parquet", "min_date": "2026-09-07", "rows": 1, "status": "done"},
                    {"dataset": "index_map", "file": "index_map/index_map.parquet", "rows": 1, "status": "done"},
                    {"dataset": "index_membership", "file": "index_membership/index_membership.parquet", "rows": 1, "status": "done"},
                ],
            )
            res = run_merge(bundle, raw_root, meta_root)
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertTrue((meta_root / "schema_valuation_daily.json").exists())
            self.assertTrue((meta_root / "schema_index_map.json").exists())
            self.assertTrue((meta_root / "schema_index_membership.json").exists())

            # Second delta merge on valuation_daily preserves existing historical row + adds new date,
            # and snapshot replacement on index_membership archives prior version.
            bundle2 = root / "bundle2"
            write_parquet(
                bundle2 / "raw" / "valuation_daily" / "valuation_daily_delta_2026-10-29_2026-10-30.parquet",
                """
                SELECT '600000.SH'::VARCHAR AS symbol, '2026-10-29'::VARCHAR AS date,
                       999.0::DOUBLE AS close, 5.0::DOUBLE AS pe_ttm, 0.5::DOUBLE AS pb_mrq,
                       1.0::DOUBLE AS ps_ttm, 2.0::DOUBLE AS pcf_ncf_ttm, 0::BIGINT AS is_st,
                       1::BIGINT AS tradestatus, 0.8::DOUBLE AS turn, 'sh.600000'::VARCHAR AS bs_code,
                       'corp_action_feed'::VARCHAR AS source
                UNION ALL
                SELECT '600000.SH', '2026-10-30', 10.2, 5.1, 0.51, 1.02, 2.04, 0, 1, 0.9, 'sh.600000', 'corp_action_feed'
                """,
            )
            write_parquet(
                bundle2 / "raw" / "index_membership" / "index_membership.parquet",
                """
                SELECT '000300.XSHG'::VARCHAR AS index_code, '2026-06-15'::VARCHAR AS effective_date,
                       '600000.XSHG'::VARCHAR AS member, 'market_feed'::VARCHAR AS source
                UNION ALL
                SELECT '000300.XSHG', '2026-09-14', '000001.XSHE', 'market_feed'
                """,
            )
            write_bundle_manifest(
                bundle2,
                [
                    {"dataset": "valuation_daily", "file": "valuation_daily/valuation_daily_delta_2026-10-29_2026-10-30.parquet", "min_date": "2026-10-29", "rows": 2, "status": "done"},
                    {"dataset": "index_membership", "file": "index_membership/index_membership.parquet", "rows": 2, "status": "done"},
                ],
            )
            res2 = run_merge(bundle2, raw_root, meta_root)
            self.assertEqual(res2.returncode, 0, msg=res2.stdout + res2.stderr)

            con = duckdb.connect()
            try:
                vrows = con.execute(
                    f"SELECT date, close FROM read_parquet('{(raw_root / 'valuation_daily/valuation_daily_2026.parquet').as_posix()}') ORDER BY date"
                ).fetchall()
            finally:
                con.close()
            self.assertEqual(vrows, [("2026-10-29", 10.0), ("2026-10-30", 10.2)])
            arch_files = list((raw_root.parent / "archive" / "index_membership").glob("*.parquet"))
            self.assertEqual(len(arch_files), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
