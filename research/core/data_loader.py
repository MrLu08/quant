"""基于 DuckDB + Polars 的纯内存只读数据访问层。

所有操作严格只读 data/raw，不向磁盘写入中间因子数据；
通过 Apache Arrow 零拷贝将 DuckDB 查询结果转为内存 Polars DataFrame。
"""

from __future__ import annotations

import gc
import os
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Iterator, Sequence

import duckdb
import numpy as np
import polars as pl

from research.core.intraday_engine import IntradayFeatureSpec


ADJ_START_DATE = date(2021, 1, 4)


class QuantDataLoader:
    """基于 DuckDB 的只读内存数据加载器。"""

    def __init__(
        self,
        data_root: str | Path | None = None,
        memory_limit: str = "12GB",
        threads: int = 8,
    ) -> None:
        resolved = data_root if data_root is not None else os.environ.get("QUANT_DATA_ROOT", "data/raw")
        self.data_root = Path(resolved)
        self.memory_limit = memory_limit
        self.threads = threads

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(":memory:")
        con.execute(f"SET memory_limit='{self.memory_limit}';")
        con.execute(f"SET threads={int(self.threads)};")
        con.execute("SET preserve_insertion_order=false;")
        return con

    def _parquet_list(self, subdir: str, years: Sequence[int]) -> list[str]:
        base = self.data_root / subdir
        if subdir == "day_k":
            files = [str(base / f"day_k_{y}.parquet") for y in years if (base / f"day_k_{y}.parquet").exists()]
        elif subdir == "stock_adj_factor":
            files = [
                str(base / f"stock_adj_factor_{y}.parquet")
                for y in years
                if (base / f"stock_adj_factor_{y}.parquet").exists()
            ]
        elif subdir == "min_k":
            files = []
            for y in years:
                files.extend(sorted(str(p) for p in base.glob(f"min_k_{y}-*.parquet")))
        else:
            raise ValueError(f"Unsupported subdir: {subdir}")
        if not files:
            raise FileNotFoundError(f"No parquet files found under {base} for years={list(years)}")
        return files

    def load_universe(self, markets: Sequence[str] = ("SH", "SZ")) -> pl.DataFrame:
        """读取 stock_directory 中的 CS 股票静态信息（含安全日期转换）。"""
        market_sql = ", ".join(f"'{m}'" for m in markets)
        dir_glob = str(self.data_root / "stock_directory" / "*.parquet")
        sql = f"""
        SELECT
            symbol,
            market,
            board_type,
            status,
            special_type,
            TRY_CAST(NULLIF(listed_date, 'NaN') AS DATE) AS listed_date,
            TRY_CAST(NULLIF(de_listed_date, 'NaN') AS DATE) AS de_listed_date,
            industry_code,
            industry_name,
            sector_code,
            sector_code_name
        FROM read_parquet('{dir_glob}')
        WHERE type = 'CS'
          AND market IN ({market_sql})
        """
        con = self._connect()
        try:
            return pl.from_arrow(con.sql(sql).to_arrow_table())
        finally:
            con.close()

    def load_daily_panel(
        self,
        start_date: str,
        end_date: str,
        markets: Sequence[str] = ("SH", "SZ"),
        min_listed_days: int = 60,
        warmup_days: int = 90,
        exclude_st: bool = False,
        min_amt_ma20: float = 0.0,
    ) -> pl.DataFrame:
        """纯内存加载日频后复权面板并附带防前视可交易与前向收益标签。

        注：
        1. `day_k` 价格除以 1000.0，成交量除以 10.0，成交额保持原始元；
        2. 联表 `stock_adj_factor`（故受限于复权因子起始日 2021-01-04）；
        3. `min_listed_days` 按 `round(min_listed_days * 1.5)` 个自然日近似过滤新股，
           避免样本起点处老股因窗口编号重置被误删；
        4. `exclude_st=True` 时按 `stock_directory` 剔除 ST/*ST/退市警示股；
        5. `min_amt_ma20 > 0` 时要求个股 20 日均成交额不低于阈值才标记为可交易；
        6. `fwd_ret_*` 列仅用于因子评测标签，严禁传入任何因子或策略信号逻辑。
        """
        start_dt = date.fromisoformat(start_date)
        end_dt = date.fromisoformat(end_date)
        load_start = max(ADJ_START_DATE, start_dt - timedelta(days=warmup_days))
        years = list(range(load_start.year, end_dt.year + 1))

        day_files = self._parquet_list("day_k", years)
        adj_files = self._parquet_list("stock_adj_factor", years)
        dir_glob = str(self.data_root / "stock_directory" / "*.parquet")
        market_sql = ", ".join(f"'{m}'" for m in markets)
        min_cal_days = int(round(min_listed_days * 1.5))

        st_filter = (
            "AND special_type = 'Normal' AND NOT regexp_matches(name, '(ST|退)')"
            if exclude_st
            else ""
        )

        sql = f"""
        WITH univ AS (
            SELECT
                symbol,
                name,
                market,
                board_type,
                special_type,
                TRY_CAST(NULLIF(listed_date, 'NaN') AS DATE) AS listed_date,
                TRY_CAST(NULLIF(de_listed_date, 'NaN') AS DATE) AS de_listed_date,
                sector_code,
                industry_code,
                industry_name
            FROM read_parquet('{dir_glob}')
            WHERE type = 'CS'
              AND market IN ({market_sql})
              {st_filter}
        ),
        adj AS (
            SELECT
                symbol,
                CAST(date AS DATE) AS dt,
                factor
            FROM read_parquet({adj_files!r})
            WHERE CAST(date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
        ),
        raw_day AS (
            SELECT
                code || '.' || market AS symbol,
                market,
                CAST(date AS DATE) AS dt,
                open / 1000.0 AS open,
                high / 1000.0 AS high,
                low / 1000.0 AS low,
                close / 1000.0 AS close,
                volume / 10.0 AS volume,
                CAST(amount AS DOUBLE) AS amount
            FROM read_parquet({day_files!r})
            WHERE market IN ({market_sql})
              AND CAST(date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
        )
        SELECT
            d.symbol,
            u.name,
            d.market,
            d.dt,
            u.board_type,
            u.special_type,
            u.sector_code,
            u.industry_code,
            u.industry_name,
            d.open,
            d.high,
            d.low,
            d.close,
            d.volume,
            d.amount,
            a.factor AS adj_factor,
            d.open * a.factor AS adj_open,
            d.high * a.factor AS adj_high,
            d.low * a.factor AS adj_low,
            d.close * a.factor AS adj_close
        FROM raw_day d
        INNER JOIN adj a
            ON d.symbol = a.symbol AND d.dt = a.dt
        INNER JOIN univ u
            ON d.symbol = u.symbol
        WHERE u.listed_date IS NOT NULL
          AND d.dt >= u.listed_date
          AND (u.de_listed_date IS NULL OR d.dt <= u.de_listed_date)
          AND date_diff('day', u.listed_date, d.dt) >= {min_cal_days}
        """

        con = self._connect()
        try:
            df = pl.from_arrow(con.sql(sql).to_arrow_table())
        finally:
            con.close()

        df = df.sort(["symbol", "dt"]).with_columns(
            pl.col("close").shift(1).over("symbol").alias("prev_close"),
            pl.col("adj_close").shift(1).over("symbol").alias("prev_adj_close"),
            pl.col("amount").rolling_mean(window_size=20, min_samples=10).over("symbol").alias("amt_ma20"),
            pl.col("adj_open").shift(-1).over("symbol").alias("next_adj_open"),
            pl.col("adj_open").shift(-2).over("symbol").alias("next2_adj_open"),
            pl.col("adj_close").shift(-1).over("symbol").alias("next_adj_close"),
            pl.col("adj_close").shift(-5).over("symbol").alias("next5_adj_close"),
            pl.when(pl.col("board_type").is_in(["GEM", "KSH"]))
            .then(0.20)
            .otherwise(0.10)
            .alias("limit_pct"),
            ((pl.col("volume") <= 0) | (pl.col("amount") <= 0)).alias("is_suspended"),
        )

        liq_ok = (
            (pl.col("amt_ma20").is_finite() & (pl.col("amt_ma20") >= float(min_amt_ma20)))
            if min_amt_ma20 > 0
            else pl.lit(True)
        )

        df = df.with_columns(
            pl.when(pl.col("amt_ma20") > 0).then(pl.col("amt_ma20").log()).otherwise(None).alias("log_amt_ma20"),
            (pl.col("adj_close") / pl.col("prev_adj_close") - 1.0).alias("ret_1d"),
            (pl.col("next_adj_close") / pl.col("adj_close") - 1.0).alias("fwd_ret_1d"),
            (pl.col("next5_adj_close") / pl.col("adj_close") - 1.0).alias("fwd_ret_5d"),
            (pl.col("next2_adj_open") / pl.col("next_adj_open") - 1.0).alias("fwd_open_to_open_1d"),
            (
                (pl.col("prev_close") > 0)
                & (pl.col("close") >= pl.col("prev_close") * (1.0 + pl.col("limit_pct")) - 0.015)
            ).alias("is_limit_up"),
            (
                (pl.col("prev_close") > 0)
                & (pl.col("close") <= pl.col("prev_close") * (1.0 - pl.col("limit_pct")) + 0.015)
            ).alias("is_limit_down"),
            ((pl.col("high") == pl.col("low")) & (pl.col("volume") > 0)).alias("is_one_word"),
        ).with_columns(
            (
                (~pl.col("is_suspended"))
                & (~(pl.col("is_one_word") & (pl.col("is_limit_up") | pl.col("is_limit_down"))))
                & liq_ok
            ).alias("tradable"),
        ).drop(["next_adj_open", "next2_adj_open", "next_adj_close", "next5_adj_close"])

        return df

    def _min_k_files_by_month(
        self,
        start_dt: date,
        end_dt: date,
        markets: Sequence[str],
    ) -> list[tuple[tuple[int, int], list[str]]]:
        """按文件名 `min_k_YYYY-MM_{MKT}.parquet` 严格裁剪月份与市场，绝不触碰越界文件。"""
        base = self.data_root / "min_k"
        if not base.exists():
            raise FileNotFoundError(f"min_k directory not found: {base}")
        market_set = {str(m) for m in markets}
        start_ym = (start_dt.year, start_dt.month)
        end_ym = (end_dt.year, end_dt.month)
        pat = re.compile(r"^min_k_(\d{4})-(\d{2})_([A-Z]+)\.parquet$")
        by_ym: dict[tuple[int, int], list[str]] = {}
        for p in sorted(base.iterdir()):
            m = pat.match(p.name)
            if not m:
                continue
            ym = (int(m.group(1)), int(m.group(2)))
            mkt = m.group(3)
            if mkt in market_set and start_ym <= ym <= end_ym:
                by_ym.setdefault(ym, []).append(str(p))
        if not by_ym:
            raise FileNotFoundError(
                f"No min_k files matched markets={sorted(market_set)}, range={start_ym}..{end_ym}"
            )
        return sorted(by_ym.items(), key=lambda kv: kv[0])

    def _connect_limited(
        self,
        *,
        memory_limit: str | None = None,
        threads: int | None = None,
        temp_directory: str | Path | None = None,
    ) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(":memory:")
        mem = memory_limit if memory_limit is not None else self.memory_limit
        thr = int(threads) if threads is not None else int(self.threads)
        con.execute(f"SET memory_limit='{mem}';")
        con.execute(f"SET threads={thr};")
        con.execute("SET preserve_insertion_order=false;")
        if temp_directory is not None:
            tdir = Path(temp_directory).expanduser().resolve()
            tdir.mkdir(parents=True, exist_ok=True)
            tdir_sql = str(tdir).replace("'", "''")
            con.execute(f"SET temp_directory='{tdir_sql}';")
        return con

    def iter_min_k_raw_chunks(
        self,
        *,
        start_date: str,
        end_date: str,
        markets: Sequence[str] = ("SH", "SZ"),
        exclude_0930: bool = True,
        warmup_days: int = 90,
        symbols: Sequence[str] | None = None,
        need_hl: bool = True,
        chunk_months: int = 1,
        memory_limit: str | None = "4GB",
        threads: int | None = 8,
        temp_directory: str | Path | None = None,
    ) -> Iterator[pl.DataFrame]:
        """纯 IO 分块读取原始 `min_k` 分钟线（按文件名严格裁剪月份与市场，零聚合语义）。"""
        market_re = re.compile(r"^[A-Z]+$")
        for m in markets:
            if not market_re.match(str(m)):
                raise ValueError(f"Invalid market code {m!r}; expected uppercase letters")
        market_sql = ", ".join(f"'{m}'" for m in markets)

        start_dt = date.fromisoformat(start_date)
        end_dt = date.fromisoformat(end_date)
        load_start = max(ADJ_START_DATE, start_dt - timedelta(days=warmup_days))
        monthly_groups = self._min_k_files_by_month(load_start, end_dt, markets)

        sym_arrow = None
        if symbols is not None:
            pairs: list[tuple[str, str]] = []
            seen_pair: set[tuple[str, str]] = set()
            for raw_sym in symbols:
                s = str(raw_sym).strip()
                if "." not in s:
                    continue
                code, mkt = s.split(".", 1)
                if mkt in markets and (mkt, code) not in seen_pair:
                    seen_pair.add((mkt, code))
                    pairs.append((mkt, code))
            if not pairs:
                return
            sym_arrow = pl.DataFrame(
                {"market": [p[0] for p in pairs], "code": [p[1] for p in pairs]}
            ).to_arrow()

        pfx = "raw." if sym_arrow is not None else ""
        bar_filter = f"AND substr({pfx}date, 12, 5) > '09:30'" if exclude_0930 else ""
        hl_sql = (
            f",\n            {pfx}high / 1000.0 AS h,\n            {pfx}low / 1000.0 AS l" if need_hl else ""
        )

        step = max(1, int(chunk_months))
        for idx in range(0, len(monthly_groups), step):
            chunk_files = [f for _, flist in monthly_groups[idx : idx + step] for f in flist]
            if not chunk_files:
                continue
            from_clause = (
                f"read_parquet({chunk_files!r}) raw\n"
                "        INNER JOIN _target_syms t\n"
                "            ON raw.market = t.market AND raw.code = t.code"
                if sym_arrow is not None
                else f"read_parquet({chunk_files!r})"
            )
            sql = f"""
        SELECT
            {pfx}code || '.' || {pfx}market AS symbol,
            CAST(substr({pfx}date, 1, 10) AS DATE) AS dt,
            CAST(substr({pfx}date, 12, 2) AS SMALLINT) * 100 + CAST(substr({pfx}date, 15, 2) AS SMALLINT) AS hm_i,
            {pfx}open / 1000.0 AS o{hl_sql},
            {pfx}close / 1000.0 AS c,
            {pfx}volume / 10.0 AS v,
            CAST({pfx}amount AS DOUBLE) AS a
        FROM {from_clause}
        WHERE {pfx}market IN ({market_sql})
          AND substr({pfx}date, 1, 10) BETWEEN '{load_start.isoformat()}' AND '{end_dt.isoformat()}'
          {bar_filter}
        """
            con = self._connect_limited(
                memory_limit=memory_limit,
                threads=threads,
                temp_directory=temp_directory,
            )
            try:
                if sym_arrow is not None:
                    con.register("_target_syms", sym_arrow)
                part = pl.from_arrow(con.sql(sql).to_arrow_table())
            finally:
                con.close()

            if part.height > 0:
                yield part
            del part
            gc.collect()

    def run_min_k_chunked_sql(
        self,
        sql_builder: Callable[[list[str], date, date, bool], str],
        *,
        start_date: str,
        end_date: str,
        markets: Sequence[str] = ("SH", "SZ"),
        warmup_days: int = 90,
        symbols: Sequence[str] | None = None,
        out_schema: dict[str, pl.DataType] | None = None,
        chunk_months: int = 1,
        memory_limit: str | None = "4GB",
        threads: int | None = 4,
        temp_directory: str | Path | None = None,
    ) -> pl.DataFrame:
        """纯 IO 分块流式 DuckDB 执行器：按文件名严格裁剪月份，零业务特征预设知识。

        `sql_builder(chunk_files, load_start, end_dt, use_target_syms_table)` 返回当前分块的 SQL 字符串。
        """
        start_dt = date.fromisoformat(start_date)
        end_dt = date.fromisoformat(end_date)
        load_start = max(ADJ_START_DATE, start_dt - timedelta(days=warmup_days))
        monthly_groups = self._min_k_files_by_month(load_start, end_dt, markets)

        empty_schema = out_schema if out_schema is not None else {"symbol": pl.Utf8, "dt": pl.Date}
        sym_arrow = None
        if symbols is not None:
            pairs: list[tuple[str, str]] = []
            seen_pair: set[tuple[str, str]] = set()
            for raw_sym in symbols:
                s = str(raw_sym).strip()
                if "." not in s:
                    continue
                code, mkt = s.split(".", 1)
                if mkt in markets and (mkt, code) not in seen_pair:
                    seen_pair.add((mkt, code))
                    pairs.append((mkt, code))
            if not pairs:
                return pl.DataFrame(schema=empty_schema)
            sym_arrow = pl.DataFrame(
                {"market": [p[0] for p in pairs], "code": [p[1] for p in pairs]}
            ).to_arrow()

        step = max(1, int(chunk_months))
        chunks: list[pl.DataFrame] = []
        for idx in range(0, len(monthly_groups), step):
            chunk_files = [f for _, flist in monthly_groups[idx : idx + step] for f in flist]
            if not chunk_files:
                continue

            sql = sql_builder(chunk_files, load_start, end_dt, sym_arrow is not None)
            con = self._connect_limited(
                memory_limit=memory_limit,
                threads=threads,
                temp_directory=temp_directory,
            )
            try:
                if sym_arrow is not None:
                    con.register("_target_syms", sym_arrow)
                part = pl.from_arrow(con.sql(sql).to_arrow_table())
            finally:
                con.close()

            if part.height > 0:
                chunks.append(part)
            gc.collect()

        if not chunks:
            return pl.DataFrame(schema=empty_schema)
        return (
            pl.concat(chunks, how="vertical")
            .unique(subset=["symbol", "dt"], keep="last")
            .sort(["symbol", "dt"])
        )

    def aggregate_intraday_features(
        self,
        start_date: str,
        end_date: str,
        markets: Sequence[str] = ("SH", "SZ"),
        exclude_0930: bool = True,
        warmup_days: int = 90,
        *,
        symbols: Sequence[str] | None = None,
        feature_specs: Sequence[IntradayFeatureSpec] | None = None,
        chunk_months: int = 3,
        memory_limit: str | None = "4GB",
        threads: int | None = 4,
        temp_directory: str | Path | None = None,
    ) -> pl.DataFrame:
        """向后兼容包装（供 stock_multifactor 等老策略复用）；委托纯 IO `run_min_k_chunked_sql`。"""
        from research.core.intraday_engine import (
            DEFAULT_MINK_V1_SPECS,
            compile_intraday_sql,
            intraday_output_schema,
        )

        specs = tuple(feature_specs) if feature_specs is not None else DEFAULT_MINK_V1_SPECS
        out_schema = intraday_output_schema(specs)
        return self.run_min_k_chunked_sql(
            lambda chunk_files, load_start, end_dt, use_target_syms_table: compile_intraday_sql(
                specs,
                chunk_files=chunk_files,
                markets=markets,
                load_start=load_start,
                end_dt=end_dt,
                exclude_0930=exclude_0930,
                use_target_syms_table=use_target_syms_table,
            ),
            start_date=start_date,
            end_date=end_date,
            markets=markets,
            warmup_days=warmup_days,
            symbols=symbols,
            out_schema=out_schema,
            chunk_months=chunk_months,
            memory_limit=memory_limit,
            threads=threads,
            temp_directory=temp_directory,
        )

    def load_etf_daily_panel(
        self,
        symbols: Sequence[str],
        start_date: str,
        end_date: str,
        warmup_days: int = 800,
        min_listed_days: int = 60,
    ) -> pl.DataFrame:
        """纯内存加载 ETF 后复权日频面板（连接 raw/day_k + derived/etf_adj_factor + raw/trade_calendar）。

        月末判定：仅对在 [load_start, end_date] 内已完整走完的自然月，取面板内实际存在的最后一个交易日为月末，
        防止源端局部缺日导致整月漏调仓；同时显式打印样本期内缺失的日历交易日审计日志。
        """
        sym_list = sorted({str(s) for s in symbols})
        if not sym_list:
            raise ValueError("symbols must not be empty")

        start_dt = date.fromisoformat(start_date)
        end_dt = date.fromisoformat(end_date)
        load_start = start_dt - timedelta(days=int(warmup_days))
        years = list(range(load_start.year, end_dt.year + 1))

        day_files = self._parquet_list("day_k", years)
        etf_adj_glob = str(self.data_root.parent / "derived" / "etf_adj_factor" / "*.parquet")
        cal_glob = str(self.data_root / "trade_calendar" / "*.parquet")
        sym_sql = ", ".join(f"'{s}'" for s in sym_list)

        cal_sql = f"""
        SELECT
            CAST(date AS DATE) AS dt,
            substr(date, 1, 7) AS ym,
            COALESCE(substr(next_trade_date, 1, 7), '') != substr(date, 1, 7) AS cal_is_me
        FROM read_parquet('{cal_glob}')
        WHERE market = 'cn'
          AND is_trading_day = 1
          AND CAST(date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
        ORDER BY dt
        """

        sql = f"""
        WITH etf_adj_all AS (
            SELECT
                symbol,
                CAST(date AS DATE) AS dt,
                CAST(adj_factor AS DOUBLE) AS adj_factor,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY CAST(date AS DATE)) AS listed_bar_idx
            FROM read_parquet('{etf_adj_glob}')
            WHERE symbol IN ({sym_sql})
              AND CAST(date AS DATE) <= DATE '{end_dt.isoformat()}'
        ),
        raw_day AS (
            SELECT
                code || '.' || market AS symbol,
                market,
                CAST(date AS DATE) AS dt,
                open / 1000.0 AS open,
                high / 1000.0 AS high,
                low / 1000.0 AS low,
                close / 1000.0 AS close,
                volume / 10.0 AS volume,
                CAST(amount AS DOUBLE) AS amount
            FROM read_parquet({day_files!r})
            WHERE (code || '.' || market) IN ({sym_sql})
              AND CAST(date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
        )
        SELECT
            d.symbol,
            d.market,
            d.dt,
            a.listed_bar_idx,
            d.open,
            d.high,
            d.low,
            d.close,
            d.volume,
            d.amount,
            a.adj_factor,
            d.open * a.adj_factor AS adj_open,
            d.high * a.adj_factor AS adj_high,
            d.low * a.adj_factor AS adj_low,
            d.close * a.adj_factor AS adj_close
        FROM raw_day d
        INNER JOIN etf_adj_all a
            ON d.symbol = a.symbol AND d.dt = a.dt
        WHERE d.dt BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
        """

        con = self._connect()
        try:
            cal_rows = con.execute(cal_sql).fetchall()
            df = pl.from_arrow(con.sql(sql).to_arrow_table())
        finally:
            con.close()

        cal_sample_dates = {r[0] for r in cal_rows if start_dt <= r[0] <= end_dt}
        completed_yms = sorted({str(r[1]) for r in cal_rows if r[2]})
        df = df.filter(pl.col("dt").is_in([r[0] for r in cal_rows]))

        panel_sample_dates = set(
            df.filter((pl.col("dt") >= start_dt) & (pl.col("dt") <= end_dt))
            .select("dt")
            .unique()
            .get_column("dt")
            .to_list()
        )
        missing_cal_days = sorted(d.isoformat() for d in (cal_sample_dates - panel_sample_dates))
        if missing_cal_days:
            print(
                f"[DataAudit] Missing {len(missing_cal_days)} calendar trading days in panel "
                f"({start_date}~{end_date}): {missing_cal_days}",
                flush=True,
            )

        return mark_completed_month_ends(df, completed_yms).sort(["symbol", "dt"]).with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias("ret_1d"),
            (pl.col("adj_close") / pl.col("adj_close").shift(60).over("symbol") - 1.0).alias("ret_60d"),
            pl.col("amount").rolling_mean(window_size=20, min_samples=10).over("symbol").alias("amt_ma20"),
            (
                (pl.col("volume") > 0)
                & (pl.col("adj_close") > 0)
                & (pl.col("listed_bar_idx") >= int(min_listed_days))
            ).alias("tradable"),
        )

    def _build_sw_pit_cte(
        self,
        sector_to_etf: dict[str, str],
        markets: Sequence[str] = ("SH", "SZ"),
        code_col_expr: str = "code",
        market_col_expr: str = "market",
    ) -> tuple[str, str]:
        """构造申万一级 PIT 区间 `[start_dt, next_start_dt)` SQL CTE 与 A 股代码前缀过滤条件。"""
        sw_hist_glob = str(self.data_root / "sw_clf_hist" / "*.parquet")
        sw_comp_glob = str(self.data_root / "sw_l1_components" / "*.parquet")
        sector_sql = ", ".join(f"'{s}'" for s in sorted(sector_to_etf.keys()))

        prefix_clauses: list[str] = []
        if "SH" in markets:
            prefix_clauses.append(f"({market_col_expr} = 'SH' AND substr({code_col_expr}, 1, 2) IN ('60', '68'))")
        if "SZ" in markets:
            prefix_clauses.append(f"({market_col_expr} = 'SZ' AND substr({code_col_expr}, 1, 2) IN ('00', '30'))")
        if not prefix_clauses:
            raise ValueError(f"Unsupported markets={markets} for A-share sector aggregation")
        stock_filter_sql = "(" + " OR ".join(prefix_clauses) + ")"

        pit_cte = f"""
        WITH latest_hist AS (
            SELECT
                code,
                substr(industry_code, 1, 2) AS prefix2,
                ROW_NUMBER() OVER (
                    PARTITION BY code
                    ORDER BY CAST(start_date AS DATE) DESC, update_time DESC
                ) AS rn
            FROM read_parquet('{sw_hist_glob}')
        ),
        prefix_map AS (
            SELECT
                lh.prefix2,
                c.sw_l1_name
            FROM latest_hist lh
            INNER JOIN read_parquet('{sw_comp_glob}') c
                ON lh.code = c.code
            WHERE lh.rn = 1
            GROUP BY lh.prefix2, c.sw_l1_name
        ),
        hist_dedup AS (
            SELECT
                code,
                CAST(start_date AS DATE) AS start_dt,
                substr(industry_code, 1, 2) AS prefix2,
                ROW_NUMBER() OVER (
                    PARTITION BY code, CAST(start_date AS DATE)
                    ORDER BY update_time DESC
                ) AS rn
            FROM read_parquet('{sw_hist_glob}')
        ),
        hist_with_end AS (
            SELECT
                code,
                start_dt,
                COALESCE(
                    LEAD(start_dt) OVER (PARTITION BY code ORDER BY start_dt),
                    DATE '2099-12-31'
                ) AS next_start_dt,
                prefix2
            FROM hist_dedup
            WHERE rn = 1
        ),
        pit_intervals AS (
            SELECT
                h.code,
                h.start_dt,
                h.next_start_dt,
                pm.sw_l1_name
            FROM hist_with_end h
            INNER JOIN prefix_map pm
                ON h.prefix2 = pm.prefix2
            WHERE pm.sw_l1_name IN ({sector_sql})
        )
        """
        return pit_cte, stock_filter_sql

    def load_sw_l1_bottom_up_daily(
        self,
        sector_to_etf: dict[str, str],
        start_date: str,
        end_date: str,
        markets: Sequence[str] = ("SH", "SZ"),
        warmup_days: int = 90,
        exclude_0930: bool = True,
        include_intraday_min: bool = True,
    ) -> pl.DataFrame:
        """纯内存流式聚合申万一级成分股日线/分钟线至 24 个目标行业并映射至代表 ETF。

        严格使用 `raw/sw_clf_hist` 点位区间 `[start_dt, next_start_dt)` 还原历史每日行业归属，
        并用 SH/SZ 股票代码前缀过滤以防指数/ETF 代码碰撞；不使用 2026 静态 `stock_directory`。
        """
        if not sector_to_etf:
            raise ValueError("sector_to_etf must not be empty")

        start_dt = date.fromisoformat(start_date)
        end_dt = date.fromisoformat(end_date)
        load_start = max(date(2020, 1, 2), start_dt - timedelta(days=int(warmup_days)))
        years = list(range(load_start.year, end_dt.year + 1))

        day_files = self._parquet_list("day_k", years)
        adj_years = [y for y in years if y >= ADJ_START_DATE.year]
        adj_files = self._parquet_list("stock_adj_factor", adj_years) if adj_years else []

        pit_cte, stock_filter_sql = self._build_sw_pit_cte(sector_to_etf, markets=markets)

        adj_cte = (
            f"""
            SELECT
                symbol,
                CAST(date AS DATE) AS dt,
                CAST(factor AS DOUBLE) AS factor
            FROM read_parquet({adj_files!r})
            WHERE CAST(date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
            """
            if adj_files
            else "SELECT CAST(NULL AS VARCHAR) AS symbol, CAST(NULL AS DATE) AS dt, CAST(NULL AS DOUBLE) AS factor WHERE FALSE"
        )

        daily_sql = f"""
        {pit_cte},
        adj AS (
            {adj_cte}
        ),
        raw_day AS (
            SELECT
                code,
                code || '.' || market AS symbol,
                CAST(date AS DATE) AS dt,
                high,
                low,
                close,
                CAST(amount AS DOUBLE) AS amount
            FROM read_parquet({day_files!r})
            WHERE {stock_filter_sql}
              AND CAST(date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
              AND volume > 0
              AND amount > 0
              AND close > 0
        ),
        stock_daily AS (
            SELECT
                p.sw_l1_name,
                d.symbol,
                d.dt,
                d.amount,
                CASE
                    WHEN d.high > d.low THEN (2.0 * d.close - d.high - d.low) / (d.high - d.low)
                    ELSE NULL
                END AS clv,
                CASE
                    WHEN a.factor IS NOT NULL AND a.factor > 0 THEN (d.close / 1000.0) * a.factor
                    ELSE NULL
                END AS adj_close
            FROM raw_day d
            INNER JOIN pit_intervals p
                ON d.code = p.code AND d.dt >= p.start_dt AND d.dt < p.next_start_dt
            LEFT JOIN adj a
                ON d.symbol = a.symbol AND d.dt = a.dt
        ),
        stock_ma AS (
            SELECT
                sw_l1_name,
                dt,
                amount,
                clv,
                adj_close,
                LAG(adj_close) OVER (PARTITION BY symbol ORDER BY dt) AS prev_adj_close,
                AVG(adj_close) OVER (
                    PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
                ) AS ma20,
                COUNT(adj_close) OVER (
                    PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
                ) AS cnt_ma20
            FROM stock_daily
        ),
        stock_feat AS (
            SELECT
                sw_l1_name,
                dt,
                amount,
                clv,
                adj_close,
                ma20,
                cnt_ma20,
                CASE
                    WHEN prev_adj_close > 0 AND adj_close > 0
                         AND ABS(adj_close / prev_adj_close - 1.0) <= 0.35
                    THEN adj_close / prev_adj_close - 1.0
                    ELSE NULL
                END AS ret_1d
            FROM stock_ma
        )
        SELECT
            sw_l1_name,
            dt,
            COUNT(*) AS sec_n_stocks,
            AVG(
                CASE
                    WHEN adj_close IS NOT NULL AND cnt_ma20 >= 15 THEN
                        CASE WHEN adj_close > ma20 THEN 1.0 ELSE 0.0 END
                    ELSE NULL
                END
            ) AS sec_breadth_above_ma20,
            SUM(CASE WHEN clv IS NOT NULL THEN clv * amount ELSE 0.0 END)
                / NULLIF(SUM(CASE WHEN clv IS NOT NULL THEN amount ELSE 0.0 END), 0.0) AS sec_clv_aw,
            SUM(CASE WHEN ret_1d IS NOT NULL THEN ret_1d * amount ELSE 0.0 END)
                / NULLIF(SUM(CASE WHEN ret_1d IS NOT NULL THEN amount ELSE 0.0 END), 0.0)
                - AVG(ret_1d) AS sec_leader_spread
        FROM stock_feat
        GROUP BY sw_l1_name, dt
        """

        con = self._connect()
        try:
            daily_sec = pl.from_arrow(con.sql(daily_sql).to_arrow_table())

            if include_intraday_min:
                bar_filter = "AND substr(date, 12, 5) > '09:30'" if exclude_0930 else ""
                start_ym = load_start.strftime("%Y-%m")
                end_ym = end_dt.strftime("%Y-%m")
                min_frames: list[pl.DataFrame] = []
                for yr in years:
                    yr_files = [f for f in self._parquet_list("min_k", [yr]) if any(f"_{m}." in f for m in markets)]
                    # 跳过明显在 load_start 之前的月度文件，减少无效扫描
                    yr_filtered: list[str] = []
                    for f in yr_files:
                        stem = Path(f).stem
                        ym_part = stem.split("_")[1] if "_" in stem else ""
                        if len(ym_part) == 7 and ym_part[4] == "-":
                            if start_ym <= ym_part <= end_ym:
                                yr_filtered.append(f)
                        else:
                            yr_filtered.append(f)
                    if not yr_filtered:
                        continue
                    yr_start = max(load_start, date(yr, 1, 1))
                    yr_end = min(end_dt, date(yr, 12, 31))
                    min_sql = f"""
                    {pit_cte},
                    stock_min AS (
                        SELECT
                            market,
                            code,
                            CAST(substr(date, 1, 10) AS DATE) AS dt,
                            COUNT(*) AS n_bars,
                            SUM(CAST(amount AS DOUBLE)) AS day_amt,
                            SUM(
                                CASE
                                    WHEN close < open THEN POWER((close - open) * 1.0 / open, 2)
                                    ELSE 0.0
                                END
                            ) AS down_var,
                            SUM(POWER((close - open) * 1.0 / open, 2)) AS tot_var
                        FROM read_parquet({yr_filtered!r})
                        WHERE {stock_filter_sql}
                          AND substr(date, 1, 10) BETWEEN '{yr_start.isoformat()}' AND '{yr_end.isoformat()}'
                          {bar_filter}
                          AND open > 0
                          AND close > 0
                          AND amount > 0
                        GROUP BY market, code, dt
                        HAVING COUNT(*) >= 60 AND SUM(POWER((close - open) * 1.0 / open, 2)) > 1e-12
                    )
                    SELECT
                        p.sw_l1_name,
                        m.dt,
                        SUM((m.down_var / m.tot_var) * m.day_amt)
                            / NULLIF(SUM(m.day_amt), 0.0) AS sec_down_vol_ratio_aw
                    FROM stock_min m
                    INNER JOIN pit_intervals p
                        ON m.code = p.code AND m.dt >= p.start_dt AND m.dt < p.next_start_dt
                    GROUP BY p.sw_l1_name, m.dt
                    """
                    min_frames.append(pl.from_arrow(con.sql(min_sql).to_arrow_table()))

                if min_frames:
                    min_sec = pl.concat(min_frames, how="vertical")
                    sec_df = daily_sec.join(min_sec, on=["sw_l1_name", "dt"], how="left")
                else:
                    sec_df = daily_sec.with_columns(pl.lit(None, dtype=pl.Float64).alias("sec_down_vol_ratio_aw"))
            else:
                sec_df = daily_sec
        finally:
            con.close()

        out = (
            sec_df.with_columns(
                pl.col("sw_l1_name")
                .replace_strict(sector_to_etf, default=None, return_dtype=pl.Utf8)
                .alias("symbol")
            )
            .filter(pl.col("symbol").is_not_null())
            .drop("sw_l1_name")
            .sort(["symbol", "dt"])
        )
        n_syms = out.select("symbol").n_unique() if out.height else 0
        sub_audit = out.filter(pl.col("dt") >= start_dt)
        avg_n = float(sub_audit.select("sec_n_stocks").mean().item() or 0.0) if sub_audit.height else 0.0
        print(
            f"[SectorAudit] bottom-up rows={out.height:,} | sectors={n_syms} | "
            f"avg_stocks_per_sector={avg_n:.1f} | range={load_start.isoformat()}~{end_dt.isoformat()}",
            flush=True,
        )
        return out

    def load_sw_l1_nonpv_daily(
        self,
        sector_to_etf: dict[str, str],
        start_date: str,
        end_date: str,
        markets: Sequence[str] = ("SH", "SZ"),
        warmup_days: int = 90,
    ) -> pl.DataFrame:
        """纯内存聚合申万一级非量价日频行业特征（资金流 / 整体法估值 / PIT 公告日财报），映射至代表 ETF。

        关键防漏口径：
        1. `raw/valuation_daily.is_st == 0 AND tradestatus == 1` 实现历史 PIT 剔 ST 与停牌；
        2. 流通市值 `circ_mv = day_k.amount / (valuation_daily.turn / 100.0)`；
        3. 行业估值用整体法 `BP` 与 `EP`（含亏损股负贡献，单股 1/PE 截断 [-2, 2]）；
        4. `financial_indicator` / `financial_balance` 严格经 `build_pit_financial_snapshots` 按公告日递增演化后再 `join_asof`，杜绝 `if_adjusted` 历史重述前视泄漏。
        """
        if not sector_to_etf:
            raise ValueError("sector_to_etf must not be empty")

        t0 = time.perf_counter()
        start_dt = date.fromisoformat(start_date)
        end_dt = date.fromisoformat(end_date)
        load_start = max(ADJ_START_DATE, start_dt - timedelta(days=int(warmup_days)))
        years = list(range(load_start.year, end_dt.year + 1))

        day_files = self._parquet_list("day_k", years)
        val_glob = str(self.data_root / "valuation_daily" / "*.parquet")
        ff_glob = str(self.data_root / "fund_flow_daily" / "*.parquet")
        fin_ind_glob = str(self.data_root / "financial_indicator" / "*.parquet")
        fin_bal_glob = str(self.data_root / "financial_balance" / "*.parquet")

        pit_cte, stock_filter_sql = self._build_sw_pit_cte(sector_to_etf, markets=markets)
        _, val_filter_sql = self._build_sw_pit_cte(
            sector_to_etf,
            markets=markets,
            code_col_expr="substr(v.symbol, 1, 6)",
            market_col_expr="substr(v.symbol, 8, 2)",
        )

        daily_sec_sql = f"""
        {pit_cte},
        raw_day AS (
            SELECT
                code,
                code || '.' || market AS symbol,
                CAST(date AS DATE) AS dt,
                CAST(amount AS DOUBLE) AS amount
            FROM read_parquet({day_files!r})
            WHERE {stock_filter_sql}
              AND CAST(date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
              AND volume > 0
              AND amount > 0
              AND close > 0
        ),
        val AS (
            SELECT
                symbol,
                CAST(date AS DATE) AS dt,
                CAST(pe_ttm AS DOUBLE) AS pe_ttm,
                CAST(pb_mrq AS DOUBLE) AS pb_mrq,
                CAST(ps_ttm AS DOUBLE) AS ps_ttm,
                CAST(turn AS DOUBLE) AS turn
            FROM read_parquet('{val_glob}')
            WHERE CAST(date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
              AND is_st = 0
              AND tradestatus = 1
        ),
        ff AS (
            SELECT
                symbol,
                CAST(date AS DATE) AS dt,
                CAST(net_value AS DOUBLE) AS net_value
            FROM read_parquet('{ff_glob}')
            WHERE CAST(date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
        ),
        joined AS (
            SELECT
                p.sw_l1_name,
                d.dt,
                d.amount,
                ff.net_value,
                v.pe_ttm,
                v.pb_mrq,
                v.ps_ttm,
                CASE
                    WHEN v.turn IS NOT NULL AND v.turn > 1e-4 AND d.amount > 0
                    THEN d.amount / (v.turn / 100.0)
                    ELSE NULL
                END AS circ_mv
            FROM raw_day d
            INNER JOIN pit_intervals p
                ON d.code = p.code AND d.dt >= p.start_dt AND d.dt < p.next_start_dt
            INNER JOIN val v
                ON d.symbol = v.symbol AND d.dt = v.dt
            LEFT JOIN ff
                ON d.symbol = ff.symbol AND d.dt = ff.dt
        )
        SELECT
            sw_l1_name,
            dt,
            COUNT(*) AS sec_nonpv_n_stocks,
            SUM(CASE WHEN net_value IS NOT NULL THEN net_value ELSE 0.0 END)
                / NULLIF(SUM(CASE WHEN net_value IS NOT NULL THEN amount ELSE 0.0 END), 0.0) AS sec_ff_net_ratio,
            SUM(CASE WHEN circ_mv IS NOT NULL AND pb_mrq IS NOT NULL AND pb_mrq > 1e-4 THEN circ_mv / pb_mrq ELSE 0.0 END)
                / NULLIF(SUM(CASE WHEN circ_mv IS NOT NULL AND pb_mrq IS NOT NULL AND pb_mrq > 1e-4 THEN circ_mv ELSE 0.0 END), 0.0) AS sec_bp_agg,
            SUM(CASE WHEN circ_mv IS NOT NULL AND pe_ttm IS NOT NULL AND ABS(pe_ttm) > 1e-4 THEN circ_mv * GREATEST(-2.0, LEAST(2.0, 1.0 / pe_ttm)) ELSE 0.0 END)
                / NULLIF(SUM(CASE WHEN circ_mv IS NOT NULL AND pe_ttm IS NOT NULL AND ABS(pe_ttm) > 1e-4 THEN circ_mv ELSE 0.0 END), 0.0) AS sec_ep_agg,
            SUM(CASE WHEN circ_mv IS NOT NULL AND ps_ttm IS NOT NULL AND ps_ttm > 1e-4 THEN circ_mv / ps_ttm ELSE 0.0 END)
                / NULLIF(SUM(CASE WHEN circ_mv IS NOT NULL AND ps_ttm IS NOT NULL AND ps_ttm > 1e-4 THEN circ_mv ELSE 0.0 END), 0.0) AS sec_sp_agg,
            SUM(CASE WHEN circ_mv IS NOT NULL AND circ_mv > 0 AND amount > 0 THEN amount ELSE 0.0 END)
                / NULLIF(SUM(CASE WHEN circ_mv IS NOT NULL AND circ_mv > 0 AND amount > 0 THEN circ_mv ELSE 0.0 END), 0.0) AS sec_turn_agg
        FROM joined
        GROUP BY sw_l1_name, dt
        """

        stock_keys_sql = f"""
        {pit_cte}
        SELECT
            v.symbol,
            CAST(v.date AS DATE) AS dt,
            p.sw_l1_name
        FROM read_parquet('{val_glob}') v
        INNER JOIN pit_intervals p
            ON substr(v.symbol, 1, 6) = p.code
           AND CAST(v.date AS DATE) >= p.start_dt
           AND CAST(v.date AS DATE) < p.next_start_dt
        WHERE {val_filter_sql}
          AND CAST(v.date AS DATE) BETWEEN DATE '{load_start.isoformat()}' AND DATE '{end_dt.isoformat()}'
          AND v.is_st = 0
          AND v.tradestatus = 1
        """

        fin_ind_sql = f"""
        SELECT
            symbol,
            date,
            end_date,
            if_adjusted,
            CAST(np_parent_company_ownersTTM AS DOUBLE) AS np_parent_company_ownersTTM
        FROM read_parquet('{fin_ind_glob}')
        WHERE CAST(date AS DATE) <= DATE '{end_dt.isoformat()}'
          AND np_parent_company_ownersTTM IS NOT NULL
        """

        fin_bal_sql = f"""
        SELECT
            symbol,
            date,
            end_date,
            if_adjusted,
            CAST(equity_parent_company AS DOUBLE) AS equity_parent_company
        FROM read_parquet('{fin_bal_glob}')
        WHERE CAST(date AS DATE) <= DATE '{end_dt.isoformat()}'
          AND equity_parent_company IS NOT NULL
          AND equity_parent_company > 0
        """

        con = self._connect()
        try:
            daily_sec = pl.from_arrow(con.sql(daily_sec_sql).to_arrow_table())
            stock_keys = pl.from_arrow(con.sql(stock_keys_sql).to_arrow_table())
            raw_ind = pl.from_arrow(con.sql(fin_ind_sql).to_arrow_table())
            raw_bal = pl.from_arrow(con.sql(fin_bal_sql).to_arrow_table())
        finally:
            con.close()

        pit_ind = build_pit_financial_snapshots(raw_ind, value_col="np_parent_company_ownersTTM")
        pit_bal = build_pit_financial_snapshots(raw_bal, value_col="equity_parent_company").rename(
            {"effective_dt": "effective_dt_bal", "end_dt": "end_dt_bal"}
        )
        del raw_ind, raw_bal

        sk_sorted = stock_keys.sort("dt")
        sk_ind = sk_sorted.join_asof(
            pit_ind.sort("effective_dt"),
            left_on="dt",
            right_on="effective_dt",
            by="symbol",
            strategy="backward",
        )
        sk_both = sk_ind.join_asof(
            pit_bal.sort("effective_dt_bal"),
            left_on="dt",
            right_on="effective_dt_bal",
            by="symbol",
            strategy="backward",
        )
        del stock_keys, sk_sorted, sk_ind, pit_ind, pit_bal

        fin_sec = (
            sk_both.filter(
                pl.col("np_parent_company_ownersTTM").is_finite()
                & pl.col("equity_parent_company").is_finite()
                & (pl.col("equity_parent_company") > 0.0)
                & (pl.col("end_dt") == pl.col("end_dt_bal"))
            )
            .group_by(["sw_l1_name", "dt"])
            .agg(
                pl.len().alias("fin_n_stocks"),
                pl.col("np_parent_company_ownersTTM").sum().alias("_sum_np"),
                pl.col("equity_parent_company").sum().alias("_sum_eq"),
            )
        )
        del sk_both

        sec_df = (
            daily_sec.join(fin_sec, on=["sw_l1_name", "dt"], how="left")
            .with_columns(
                pl.when(
                    pl.col("fin_n_stocks").is_not_null()
                    & (
                        pl.col("fin_n_stocks")
                        >= pl.max_horizontal(
                            pl.lit(3),
                            (pl.col("sec_nonpv_n_stocks").cast(pl.Float64) * 0.30).ceil().cast(pl.Int64),
                        )
                    )
                    & (pl.col("_sum_eq") > 0.0)
                )
                .then(pl.col("_sum_np") / pl.col("_sum_eq"))
                .otherwise(None)
                .alias("sec_roe_ttm_agg")
            )
            .drop(["_sum_np", "_sum_eq"])
        )

        out = (
            sec_df.with_columns(
                pl.col("sw_l1_name")
                .replace_strict(sector_to_etf, default=None, return_dtype=pl.Utf8)
                .alias("symbol")
            )
            .filter(pl.col("symbol").is_not_null())
            .drop("sw_l1_name")
            .sort(["symbol", "dt"])
        )

        sub_audit = out.filter(pl.col("dt") >= start_dt)
        n_syms = out.select("symbol").n_unique() if out.height else 0
        avg_n = float(sub_audit.select("sec_nonpv_n_stocks").mean().item() or 0.0) if sub_audit.height else 0.0
        cov_ff = float(sub_audit.select(pl.col("sec_ff_net_ratio").is_finite().mean()).item() or 0.0) if sub_audit.height else 0.0
        cov_bp = float(sub_audit.select(pl.col("sec_bp_agg").is_finite().mean()).item() or 0.0) if sub_audit.height else 0.0
        cov_ep = float(sub_audit.select(pl.col("sec_ep_agg").is_finite().mean()).item() or 0.0) if sub_audit.height else 0.0
        cov_sp = float(sub_audit.select(pl.col("sec_sp_agg").is_finite().mean()).item() or 0.0) if sub_audit.height else 0.0
        cov_turn = float(sub_audit.select(pl.col("sec_turn_agg").is_finite().mean()).item() or 0.0) if sub_audit.height else 0.0
        cov_roe = float(sub_audit.select(pl.col("sec_roe_ttm_agg").is_finite().mean()).item() or 0.0) if sub_audit.height else 0.0
        el_s = round(time.perf_counter() - t0, 3)
        print(
            f"[NonPvAudit] rows={out.height:,} | sectors={n_syms} | avg_non_st={avg_n:.1f} | "
            f"cov(ff={cov_ff*100:.1f}%, bp={cov_bp*100:.1f}%, ep={cov_ep*100:.1f}%, "
            f"sp={cov_sp*100:.1f}%, turn={cov_turn*100:.1f}%, roe={cov_roe*100:.1f}%) | "
            f"elapsed={el_s:.3f}s",
            flush=True,
        )
        return out


def build_pit_financial_snapshots(
    fin_df: pl.DataFrame,
    value_col: str,
) -> pl.DataFrame:
    """将含 `if_adjusted` 重述记录的财报表按公告日严格递增演化为无前视快照序列。

    关键防漏：按 `(symbol, ann_dt, end_dt, if_adjusted)` 排序，仅当新记录的 `(end_dt, ann_dt, if_adjusted)`
    严格大于截至当日已见最佳键时才在 `effective_dt = ann_dt` 更新状态。
    """
    schema = {"symbol": pl.Utf8, "effective_dt": pl.Date, "end_dt": pl.Date, value_col: pl.Float64}
    if fin_df.height == 0:
        return pl.DataFrame(schema=schema)

    ann_expr = (
        pl.col("date")
        if fin_df.schema.get("date") == pl.Date
        else pl.col("date").cast(pl.Utf8).str.slice(0, 10).str.to_date("%Y-%m-%d")
    )
    end_expr = (
        pl.col("end_date")
        if fin_df.schema.get("end_date") == pl.Date
        else pl.col("end_date").cast(pl.Utf8).str.slice(0, 10).str.to_date("%Y-%m-%d")
    )
    work = (
        fin_df.with_columns(
            pl.col("symbol").cast(pl.Utf8),
            ann_expr.alias("_ann_dt"),
            end_expr.alias("_end_dt"),
            pl.col("if_adjusted").fill_null(0).cast(pl.Int64).alias("_if_adj"),
            pl.col(value_col).cast(pl.Float64).alias("_val"),
        )
        .filter(
            pl.col("symbol").is_not_null()
            & pl.col("_ann_dt").is_not_null()
            & pl.col("_end_dt").is_not_null()
            & pl.col("_val").is_finite()
        )
        .sort(["symbol", "_ann_dt", "_end_dt", "_if_adj"])
    )
    if work.height == 0:
        return pl.DataFrame(schema=schema)

    out_rows: list[tuple[str, date, date, float]] = []
    cur_sym: str | None = None
    best_key: tuple[date, date, int] | None = None

    for sym, ann_dt, end_dt, if_adj, val in work.select(
        ["symbol", "_ann_dt", "_end_dt", "_if_adj", "_val"]
    ).iter_rows():
        if sym != cur_sym:
            cur_sym = sym
            best_key = None
        cand_key = (end_dt, ann_dt, int(if_adj))
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            rec = (sym, ann_dt, end_dt, float(val))
            if out_rows and out_rows[-1][0] == sym and out_rows[-1][1] == ann_dt:
                out_rows[-1] = rec
            else:
                out_rows.append(rec)

    return pl.DataFrame(out_rows, schema=schema, orient="row").sort(["symbol", "effective_dt"])


def mark_completed_month_ends(
    df: pl.DataFrame,
    completed_yms: Sequence[str],
    date_col: str = "dt",
) -> pl.DataFrame:
    """对已完整走完的自然月，按面板内实际最后交易日标记 `is_month_end`。"""
    ym_set = sorted(set(completed_yms))
    return (
        df.with_columns(pl.col(date_col).dt.strftime("%Y-%m").alias("_ym"))
        .with_columns(
            (
                pl.col("_ym").is_in(ym_set)
                & (pl.col(date_col) == pl.col(date_col).max().over("_ym"))
            ).alias("is_month_end")
        )
        .drop("_ym")
    )


def build_pit_intervals_from_df(
    hist_df: pl.DataFrame,
    prefix_map: dict[str, str],
    target_sectors: set[str] | None = None,
) -> pl.DataFrame:
    """由申万历史分类变更表构造无前视（PIT）左闭右开行业区间表 `[start_dt, next_start_dt)`。

    关键时序：必须在过滤目标行业之前，基于个股全部历史变更记录计算 `next_start_dt`，
    避免个股调出目标行业后错误延续旧行业标签。
    """
    if hist_df.height == 0:
        return pl.DataFrame(
            schema={
                "code": pl.Utf8,
                "start_dt": pl.Date,
                "next_start_dt": pl.Date,
                "sw_l1_name": pl.Utf8,
            }
        )

    start_expr = (
        pl.col("start_date")
        if hist_df.schema.get("start_date") == pl.Date
        else pl.col("start_date").cast(pl.Utf8).str.slice(0, 10).str.to_date("%Y-%m-%d")
    )
    work = hist_df.with_columns(
        pl.col("code").cast(pl.Utf8),
        start_expr.alias("start_dt"),
        pl.col("industry_code").cast(pl.Utf8).str.slice(0, 2).alias("_prefix2"),
    )
    sort_cols = ["code", "start_dt", "update_time"] if "update_time" in work.columns else ["code", "start_dt"]
    dedup = work.sort(sort_cols).group_by(["code", "start_dt"], maintain_order=True).last()

    with_end = dedup.sort(["code", "start_dt"]).with_columns(
        pl.col("start_dt").shift(-1).over("code").fill_null(date(2099, 12, 31)).alias("next_start_dt"),
        pl.col("_prefix2").replace_strict(prefix_map, default=None, return_dtype=pl.Utf8).alias("sw_l1_name"),
    )
    out = with_end.filter(pl.col("sw_l1_name").is_not_null())
    if target_sectors is not None:
        out = out.filter(pl.col("sw_l1_name").is_in(sorted(target_sectors)))
    return out.select(["code", "start_dt", "next_start_dt", "sw_l1_name"])

