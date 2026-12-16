"""轻量级 OpenAI 兼容 LLM 客户端（SSE 流式读写 / 预算熔断 / 脱敏用量独立统计）。

遵循奥卡姆剃刀原则：只用基础 `/v1/chat/completions` + 本地正则提取 JSON，
不引入重型 Agent 框架依赖；无 httpx 时仅在真实发请求时延迟导入。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

DEFAULT_SECRETS_PATH = Path(os.environ.get("QUANT_SECRETS_PATH", ".secrets.env"))


class BudgetExceededError(RuntimeError):
    """达到单次运行 LLM 调用次数或 Token 预算上限。"""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout_s: float = 300.0
    min_interval_s: float = 1.5
    max_retries: int = 2
    max_calls_per_run: int = 80
    max_total_tokens_per_run: int = 3_000_000
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float
    reasoning_tokens: int = 0
    cached_tokens: int = 0


def load_env_file(path: Path | str = DEFAULT_SECRETS_PATH) -> dict[str, str]:
    """读取本地 .secrets.env（不覆盖进程已有环境变量，且不返回给日志）。"""
    p = Path(path)
    loaded: dict[str, str] = {}
    if not p.exists():
        return loaded
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            loaded[key] = val
            os.environ.setdefault(key, val)
    return loaded


def resolve_llm_config(
    llm_cfg: Mapping[str, Any] | None = None,
    secrets_path: Path | str = DEFAULT_SECRETS_PATH,
) -> LLMConfig:
    """结合配置字典、环境变量与 .secrets.env 解析 LLMConfig。"""
    load_env_file(secrets_path)
    cfg = llm_cfg or {}
    base_url_env = str(cfg.get("base_url_env") or "AUTOFACTOR_LLM_BASE_URL")
    api_key_env = str(cfg.get("api_key_env") or "AUTOFACTOR_LLM_API_KEY")
    model_env = str(cfg.get("model_env") or "AUTOFACTOR_LLM_MODEL")
    reasoning_effort_env = str(cfg.get("reasoning_effort_env") or "AUTOFACTOR_LLM_REASONING_EFFORT")

    base_url = os.environ.get(base_url_env, "").strip().rstrip("/")
    api_key = os.environ.get(api_key_env, "").strip()
    model = os.environ.get(model_env, "").strip() or str(cfg.get("default_model") or "deepseek-chat")
    raw_effort = cfg.get("reasoning_effort")
    reasoning_effort = (
        os.environ.get(reasoning_effort_env, "").strip()
        or (str(raw_effort).strip() if raw_effort else None)
    )

    if not base_url:
        raise ValueError(f"Missing LLM base URL in env var {base_url_env!r}")
    if not api_key:
        raise ValueError(f"Missing LLM API key in env var {api_key_env!r}")

    return LLMConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout_s=float(cfg.get("timeout_s", 300.0)),
        min_interval_s=float(cfg.get("min_interval_s", 1.5)),
        max_retries=int(cfg.get("max_retries", 2)),
        max_calls_per_run=int(cfg.get("max_calls_per_run", 80)),
        max_total_tokens_per_run=int(cfg.get("max_total_tokens_per_run", 3_000_000)),
        reasoning_effort=reasoning_effort,
    )


def extract_json_block(text: str) -> Any:
    """从大模型文本中稳健提取 JSON 对象或数组（兼容 ```json 代码块与前后说明文字）。"""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty LLM response when expecting JSON")

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
    for block in fenced:
        cand = block.strip()
        if not cand:
            continue
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    stripped = raw.lstrip()
    if stripped.startswith("["):
        try:
            obj, _ = decoder.raw_decode(stripped)
            return obj
        except json.JSONDecodeError as exc:
            raise ValueError(f"Truncated or invalid JSON array from LLM response: {raw[:200]!r}") from exc

    for idx, ch in enumerate(raw):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(raw[idx:])
                return obj
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Failed to extract valid JSON from LLM response: {raw[:200]!r}")


def parse_sse_lines(lines: Iterable[str], default_model: str = "") -> dict[str, Any]:
    """解析 OpenAI 兼容 SSE 流式行，仅拼接 `delta.content`（过滤 reasoning_content）并汇总 usage。"""
    chunks: list[str] = []
    model_used = default_model
    usage: dict[str, Any] = {}

    for raw_line in lines:
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            break
        try:
            evt = json.loads(payload_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        if evt.get("model"):
            model_used = str(evt["model"])
        if isinstance(evt.get("usage"), dict) and evt["usage"]:
            usage = evt["usage"]
        choices = evt.get("choices") or []
        if choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta") or choices[0].get("message") or {}
            content_piece = delta.get("content")
            if isinstance(content_piece, str) and content_piece:
                chunks.append(content_piece)

    return {
        "model": model_used,
        "choices": [{"message": {"content": "".join(chunks)}}],
        "usage": usage,
    }


def _default_httpx_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> tuple[int, dict[str, Any], str]:
    import httpx

    timeout = httpx.Timeout(connect=15.0, read=timeout_s, write=30.0, pool=15.0)
    base_payload = {k: v for k, v in payload.items() if k not in ("stream", "stream_options")}

    with httpx.Client(timeout=timeout) as client:
        for include_usage in (True, False):
            req_payload = {**base_payload, "stream": True}
            if include_usage:
                req_payload["stream_options"] = {"include_usage": True}
            with client.stream("POST", url, headers=headers, json=req_payload) as resp:
                if resp.status_code == 400 and include_usage:
                    resp.read()
                    continue
                if resp.status_code != 200:
                    raw_bytes = resp.read()
                    raw_text = raw_bytes.decode("utf-8", errors="replace")
                    try:
                        data = json.loads(raw_text)
                    except Exception:
                        data = {}
                    return resp.status_code, data, raw_text

                ctype = (resp.headers.get("content-type") or "").lower()
                if "text/event-stream" in ctype or not ctype:
                    data = parse_sse_lines(resp.iter_lines(), default_model=str(payload.get("model") or ""))
                    return 200, data, ""

                raw_bytes = resp.read()
                raw_text = raw_bytes.decode("utf-8", errors="replace")
                if raw_text.lstrip().startswith("data:"):
                    data = parse_sse_lines(raw_text.splitlines(), default_model=str(payload.get("model") or ""))
                    return 200, data, ""
                try:
                    data = json.loads(raw_text)
                except Exception:
                    data = {}
                return resp.status_code, data, raw_text

    return 400, {}, "Failed streaming request"


class LLMClient:
    """带硬预算闸门、退避重试与独立脱敏账本的串行 LLM 客户端。"""

    def __init__(
        self,
        config: LLMConfig,
        *,
        run_id: str = "manual",
        log_path: Path | str | None = None,
        post_fn: Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, dict[str, Any], str]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.run_id = run_id
        self.log_path = Path(log_path) if log_path is not None else None
        self._post_fn = post_fn or _default_httpx_post
        self._sleep = sleep_fn
        self._last_call_ts: float = 0.0
        self.calls_used: int = 0
        self.tokens_used: int = 0

        if self.log_path and self.log_path.exists():
            stats = summarize_usage(self.log_path)
            self.calls_used = int(stats["total_calls"])
            self.tokens_used = int(stats["total_tokens"])

    def _check_budget(self) -> None:
        if self.calls_used >= self.config.max_calls_per_run:
            raise BudgetExceededError(
                f"LLM call budget exceeded: {self.calls_used} >= {self.config.max_calls_per_run}"
            )
        if self.tokens_used >= self.config.max_total_tokens_per_run:
            raise BudgetExceededError(
                f"LLM token budget exceeded: {self.tokens_used} >= {self.config.max_total_tokens_per_run}"
            )

    def _append_audit_log(self, row: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        round_id: int = 0,
        stage: str = "general",
    ) -> LLMResponse:
        """发送一次串行对话请求，执行限流、重试、预算计数与脱敏日志留痕。"""
        self._check_budget()

        if self._last_call_ts > 0 and self.config.min_interval_s > 0:
            elapsed = time.monotonic() - self._last_call_ts
            if elapsed < self.config.min_interval_s:
                self._sleep(self.config.min_interval_s - elapsed)

        endpoint = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [dict(m) for m in messages],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort

        last_err: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            t0 = time.monotonic()
            try:
                status_code, data, raw_text = self._post_fn(endpoint, headers, payload, self.config.timeout_s)
                latency = round(time.monotonic() - t0, 3)
                self._last_call_ts = time.monotonic()

                if status_code == 200 and isinstance(data, dict) and data.get("choices"):
                    content = str(data["choices"][0].get("message", {}).get("content") or "")
                    usage = data.get("usage") or {}
                    p_tok = int(usage.get("prompt_tokens") or 0)
                    c_tok = int(usage.get("completion_tokens") or 0)
                    t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
                    r_tok = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
                    cached_tok = int(
                        ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
                        or usage.get("prompt_cache_hit_tokens")
                        or ((usage.get("completion_tokens_details") or {}).get("cached_tokens"))
                        or 0
                    )
                    model_used = str(data.get("model") or self.config.model)

                    self.calls_used += 1
                    self.tokens_used += t_tok
                    self._append_audit_log(
                        {
                            "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                            "run_id": self.run_id,
                            "round_id": round_id,
                            "stage": stage,
                            "model": model_used,
                            "reasoning_effort": self.config.reasoning_effort,
                            "status": "ok",
                            "http_status": status_code,
                            "latency_s": latency,
                            "prompt_tokens": p_tok,
                            "cached_tokens": cached_tok,
                            "completion_tokens": c_tok,
                            "reasoning_tokens": r_tok,
                            "total_tokens": t_tok,
                            "error": None,
                        }
                    )
                    return LLMResponse(
                        content=content,
                        model=model_used,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        latency_s=latency,
                        reasoning_tokens=r_tok,
                        cached_tokens=cached_tok,
                    )

                retryable = status_code in (429, 500, 502, 503, 504)
                err_msg = f"HTTP {status_code}: {raw_text[:200]}"
                if not retryable or attempt >= self.config.max_retries:
                    self.calls_used += 1
                    self._append_audit_log(
                        {
                            "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                            "run_id": self.run_id,
                            "round_id": round_id,
                            "stage": stage,
                            "model": self.config.model,
                            "reasoning_effort": self.config.reasoning_effort,
                            "status": "error",
                            "http_status": status_code,
                            "latency_s": latency,
                            "prompt_tokens": 0,
                            "cached_tokens": 0,
                            "completion_tokens": 0,
                            "reasoning_tokens": 0,
                            "total_tokens": 0,
                            "error": err_msg,
                        }
                    )
                    raise RuntimeError(err_msg)
                last_err = RuntimeError(err_msg)
            except Exception as exc:
                if isinstance(exc, RuntimeError) and str(exc).startswith("HTTP "):
                    raise
                latency = round(time.monotonic() - t0, 3)
                self._last_call_ts = time.monotonic()
                last_err = exc
                if attempt >= self.config.max_retries:
                    self.calls_used += 1
                    self._append_audit_log(
                        {
                            "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                            "run_id": self.run_id,
                            "round_id": round_id,
                            "stage": stage,
                            "model": self.config.model,
                            "reasoning_effort": self.config.reasoning_effort,
                            "status": "error",
                            "http_status": None,
                            "latency_s": latency,
                            "prompt_tokens": 0,
                            "cached_tokens": 0,
                            "completion_tokens": 0,
                            "reasoning_tokens": 0,
                            "total_tokens": 0,
                            "error": str(exc)[:200],
                        }
                    )
                    raise

            backoff = min(8.0, 1.5 * (2**attempt))
            self._sleep(backoff)

        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    def chat_json(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        round_id: int = 0,
        stage: str = "general",
    ) -> tuple[Any, LLMResponse]:
        """调用对话接口并解析 JSON；若格式不合法则在预算内追加 1 次纠错重试。"""
        resp = self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            round_id=round_id,
            stage=stage,
        )
        try:
            return extract_json_block(resp.content), resp
        except ValueError as first_err:
            retry_msgs = [
                *messages,
                {"role": "assistant", "content": resp.content},
                {
                    "role": "user",
                    "content": f"Your previous output could not be parsed as valid JSON ({first_err}). "
                    "Return ONLY a valid JSON object/array with no extra commentary.",
                },
            ]
            resp2 = self.chat(
                retry_msgs,
                temperature=0.1,
                max_tokens=max_tokens,
                round_id=round_id,
                stage=f"{stage}_json_retry",
            )
            return extract_json_block(resp2.content), resp2


def summarize_usage(log_path: Path | str) -> dict[str, Any]:
    """汇总某次运行或全量 llm_calls.jsonl 的调用次数、耗时与 Token 消耗。"""
    p = Path(log_path)
    summary: dict[str, Any] = {
        "total_calls": 0,
        "ok_calls": 0,
        "error_calls": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "cache_hit_rate": 0.0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "total_latency_s": 0.0,
        "by_stage": {},
        "by_model": {},
    }
    if not p.exists():
        return summary

    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        summary["total_calls"] += 1
        if row.get("status") == "ok":
            summary["ok_calls"] += 1
        else:
            summary["error_calls"] += 1
        p_tok = int(row.get("prompt_tokens") or 0)
        cached_tok = int(row.get("cached_tokens") or 0)
        c_tok = int(row.get("completion_tokens") or 0)
        r_tok = int(row.get("reasoning_tokens") or 0)
        t_tok = int(row.get("total_tokens") or 0)
        lat = float(row.get("latency_s") or 0.0)
        summary["prompt_tokens"] += p_tok
        summary["cached_tokens"] += cached_tok
        summary["completion_tokens"] += c_tok
        summary["reasoning_tokens"] += r_tok
        summary["total_tokens"] += t_tok
        summary["total_latency_s"] = round(summary["total_latency_s"] + lat, 3)

        stage = str(row.get("stage") or "unknown")
        st_rec = summary["by_stage"].setdefault(stage, {"calls": 0, "total_tokens": 0})
        st_rec["calls"] += 1
        st_rec["total_tokens"] += t_tok

        model = str(row.get("model") or "unknown")
        m_rec = summary["by_model"].setdefault(model, {"calls": 0, "total_tokens": 0})
        m_rec["calls"] += 1
        m_rec["total_tokens"] += t_tok

    if summary["prompt_tokens"] > 0:
        summary["cache_hit_rate"] = round(summary["cached_tokens"] / summary["prompt_tokens"], 4)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoFactor LLM Gateway Client")
    parser.add_argument("--smoke", action="store_true", help="Send a minimal JSON ping to verify connectivity.")
    parser.add_argument("--secrets", default=str(DEFAULT_SECRETS_PATH), help="Path to .secrets.env")
    parser.add_argument("--reasoning-effort", default=None, help="Optional reasoning effort (none/low/high/max).")
    args = parser.parse_args()

    if args.smoke:
        llm_overrides = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
        cfg = resolve_llm_config(llm_cfg=llm_overrides, secrets_path=args.secrets)
        client = LLMClient(cfg, run_id="smoke")
        parsed, resp = client.chat_json(
            [{"role": "user", "content": 'Return JSON only: {"status": "ok", "echo": "autofactor"}'}],
            temperature=0.0,
            max_tokens=2048 if cfg.reasoning_effort else 64,
            stage="smoke",
        )
        print(
            json.dumps(
                {
                    "parsed": parsed,
                    "model": resp.model,
                    "reasoning_effort": cfg.reasoning_effort,
                    "latency_s": resp.latency_s,
                    "cached_tokens": resp.cached_tokens,
                    "reasoning_tokens": resp.reasoning_tokens,
                    "total_tokens": resp.total_tokens,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
