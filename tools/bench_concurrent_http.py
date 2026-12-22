#!/usr/bin/env python3
"""Concurrent HTTP SSE benchmark & ~500/~1000-token prefill probes for dsv41-loom-serve.

Pure Python stdlib only (no third-party dependencies).
"""

import argparse
import concurrent.futures
import http.client
import json
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request


_METRIC_RE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)$'
)


def parse_metrics(text):
    """Parse Prometheus text exposition format into a dict keyed by (name, labels)."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _METRIC_RE.match(line)
        if m:
            out[(m.group(1), m.group(2) or "")] = float(m.group(3))
    return out


def fetch_metrics(host, port, timeout):
    """Fetch /metrics text and return parsed dict, or None on error."""
    url = f"http://{host}:{port}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=min(timeout, 15)) as resp:
            if resp.status == 200:
                return parse_metrics(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, OSError, TimeoutError):
        return None
    return None


def find_metric_value(metrics, name, label_substr=None):
    if not metrics:
        return None
    for (k_name, k_labels), val in metrics.items():
        if k_name == name and (label_substr is None or label_substr in k_labels):
            return val
    return None


def percentile(values, p):
    """Linear-interpolated percentile in [0, 100] (works for len == 1)."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (p / 100.0) * (len(s) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    frac = rank - lo
    return s[lo] + frac * (s[hi] - s[lo])


def build_prefill_prompt(num_paragraphs=5):
    """Deterministic English prompt for prefill benchmarking (~93 raw tok/paragraph)."""
    paragraph = (
        "Modern unified-memory GPU architectures couple wide LPDDR5X memory channels "
        "with large shared caches and dozens of SIMD compute units. When decoding "
        "autoregressive transformer models one token at a time, arithmetic intensity "
        "is dominated by weight streaming bandwidth, whereas prompt prefill and "
        "multi-sequence continuous batching amortize every weight read across many "
        "rows to approach peak matrix compute throughput. Accurate scheduling ensures "
        "low time to first token without sacrificing concurrent aggregate throughput. "
    )
    # 5 paragraphs -> ~470 raw tok (~500 w/ template); 10 paragraphs -> ~930 raw tok (~950-1000 w/ template, <=1024).
    body = "".join(f"Paragraph {i + 1}: {paragraph}" for i in range(num_paragraphs))
    return body + "Summarize the core tradeoff in two sentences."


def run_one_stream(host, port, model, prompt, max_tokens, temperature, timeout, barrier):
    """Open HTTP connection, synchronize on barrier, stream SSE response, collect metrics."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Content-Length": str(len(body)),
        "Connection": "close",
    }

    res = {
        "ok": False,
        "status": 0,
        "error": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "chunk_tokens": 0,
        "t_start": 0.0,
        "t_first": None,
        "t_end": 0.0,
    }

    conn = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.connect()
    except Exception as exc:
        res["error"] = f"connect error: {exc}"
        if barrier is not None:
            try:
                barrier.abort()
            except Exception:
                pass
        if conn is not None:
            conn.close()
        return res

    if barrier is not None:
        try:
            barrier.wait()
        except threading.BrokenBarrierError as exc:
            res["error"] = f"barrier broken: {exc}"
            conn.close()
            return res

    t_start = time.perf_counter()
    res["t_start"] = t_start

    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        res["status"] = resp.status
        if resp.status != 200:
            err_body = resp.read(512).decode("utf-8", errors="replace").strip()
            res["error"] = f"HTTP {resp.status}: {err_body}"
            res["t_end"] = time.perf_counter()
            return res

        usage_prompt = 0
        usage_completion = 0
        chunk_count = 0
        t_first = None

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = obj.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    usage_prompt = usage["prompt_tokens"]
                if isinstance(usage.get("completion_tokens"), int):
                    usage_completion = usage["completion_tokens"]

            choices = obj.get("choices")
            if isinstance(choices, list) and choices:
                delta = choices[0].get("delta")
                if isinstance(delta, dict):
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content")
                    if (isinstance(content, str) and content) or (
                        isinstance(reasoning, str) and reasoning
                    ):
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunk_count += 1

        t_end = time.perf_counter()
        res["t_first"] = t_first
        res["t_end"] = t_end
        res["prompt_tokens"] = usage_prompt
        res["chunk_tokens"] = chunk_count
        res["completion_tokens"] = usage_completion if usage_completion > 0 else chunk_count
        res["ok"] = True
        return res
    except Exception as exc:
        res["error"] = str(exc)
        res["t_end"] = time.perf_counter()
        return res
    finally:
        conn.close()


def run_batch(host, port, model, batch_size, max_tokens, temperature, timeout):
    """Run B barrier-synchronized streaming chat completion requests."""
    prompts = [
        (
            f"[Stream {i + 1}] Explain concisely how memory bandwidth, cache locality, "
            "continuous batching, and speculative decoding affect LLM inference throughput "
            "and latency on modern GPU architectures."
        )
        for i in range(batch_size)
    ]

    metrics_before = fetch_metrics(host, port, timeout) if batch_size == 1 else None
    barrier = threading.Barrier(batch_size, timeout=min(timeout, 30)) if batch_size > 1 else None

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as pool:
        futs = [
            pool.submit(
                run_one_stream,
                host,
                port,
                model,
                prompts[i],
                max_tokens,
                temperature,
                timeout,
                barrier,
            )
            for i in range(batch_size)
        ]
        for fut in futs:
            results.append(fut.result())

    metrics_after = fetch_metrics(host, port, timeout) if batch_size == 1 else None

    ok_res = [r for r in results if r["ok"]]
    err_res = [r for r in results if not r["ok"]]

    if ok_res:
        t0 = min(r["t_start"] for r in ok_res)
        t1 = max(r["t_end"] for r in ok_res)
        wall_s = max(t1 - t0, 1e-9)
        n_ok = len(ok_res)
        total_prompt_tok = sum(r["prompt_tokens"] for r in ok_res)
        avg_prompt_tok = total_prompt_tok / n_ok
        total_tok = sum(r["completion_tokens"] for r in ok_res)
        avg_comp = total_tok / n_ok
        agg_tok_s = total_tok / wall_s
        per_stream_rates = [
            r["completion_tokens"] / max(r["t_end"] - r["t_start"], 1e-9) for r in ok_res
        ]
        per_stream_tok_s = statistics.mean(per_stream_rates)
        ttfts = [
            (r["t_first"] - r["t_start"]) * 1000.0
            for r in ok_res
            if r["t_first"] is not None
        ]
        ttft_p50 = percentile(ttfts, 50.0)
        ttft_p95 = percentile(ttfts, 95.0)
        decode_rates = [
            (r["completion_tokens"] - 1) / max(r["t_end"] - r["t_first"], 1e-9)
            for r in ok_res
            if r["t_first"] is not None and r["completion_tokens"] > 1 and r["t_end"] > r["t_first"]
        ]
        decode_stream_tok_s = statistics.mean(decode_rates) if decode_rates else 0.0
        dec_wall_s = wall_s - (ttft_p50 / 1000.0)
        if dec_wall_s > 0.0 and total_tok > n_ok:
            dec_ms_step = (dec_wall_s * 1000.0) / max(1.0, avg_comp - 1.0)
            dec_agg_tok_s = (total_tok - n_ok) / dec_wall_s
        else:
            dec_ms_step = 0.0
            dec_agg_tok_s = 0.0
    else:
        wall_s = 0.0
        total_prompt_tok = 0
        avg_prompt_tok = 0.0
        total_tok = 0
        agg_tok_s = 0.0
        per_stream_tok_s = 0.0
        ttft_p50 = 0.0
        ttft_p95 = 0.0
        decode_stream_tok_s = 0.0
        dec_ms_step = 0.0
        dec_agg_tok_s = 0.0

    dspark_info = None
    if metrics_before is not None and metrics_after is not None:
        p0 = find_metric_value(metrics_before, "loom_serve_draft_tokens_total", "draft_proposed_tokens")
        p1 = find_metric_value(metrics_after, "loom_serve_draft_tokens_total", "draft_proposed_tokens")
        a0 = find_metric_value(metrics_before, "loom_serve_draft_tokens_total", "draft_accepted_inputs")
        a1 = find_metric_value(metrics_after, "loom_serve_draft_tokens_total", "draft_accepted_inputs")
        if None not in (p0, p1, a0, a1):
            dp = int(round(p1 - p0))
            da = int(round(a1 - a0))
            rate = (100.0 * da / dp) if dp > 0 else 0.0
            dspark_info = (dp, da, rate)

    print(
        f"B={batch_size:<3d} | ok={len(ok_res):>2d}/{batch_size:<2d} | "
        f"wall={wall_s:6.2f}s | prompt_toks={total_prompt_tok:<5d} (avg={avg_prompt_tok:5.1f}) | "
        f"tok={total_tok:<5d} | agg={agg_tok_s:7.2f} tok/s | "
        f"stream={per_stream_tok_s:6.2f} tok/s (dec={decode_stream_tok_s:6.2f}) | "
        f"dec_ms_step={dec_ms_step:6.1f}ms dec_agg_tok_s={dec_agg_tok_s:7.2f} | "
        f"TTFT p50={ttft_p50:7.1f}ms p95={ttft_p95:7.1f}ms"
    )
    if dspark_info is not None:
        dp, da, rate = dspark_info
        print(f"      DSpark /metrics delta: proposed={dp} accepted={da} accept_rate={rate:.1f}%")
    if err_res:
        sample = err_res[0]["error"]
        print(f"      ERRORS ({len(err_res)}): {sample}", file=sys.stderr)

    return len(ok_res) == batch_size


def run_prefill_case(host, port, model, temperature, timeout, label, num_paragraphs):
    """Run a single prompt prefill test (max_tokens=16, B=1) for a target size."""
    prompt = build_prefill_prompt(num_paragraphs=num_paragraphs)
    m_before = fetch_metrics(host, port, timeout)
    res = run_one_stream(host, port, model, prompt, 16, temperature, timeout, None)
    m_after = fetch_metrics(host, port, timeout)

    if not res["ok"]:
        print(f"PREFILL[{label}] | FAILED: {res['error']}", file=sys.stderr)
        return False

    ttft_ms = ((res["t_first"] - res["t_start"]) * 1000.0) if res["t_first"] is not None else 0.0
    prompt_tok = res["prompt_tokens"]
    prefill_tok_s = (prompt_tok / (ttft_ms / 1000.0)) if (prompt_tok > 0 and ttft_ms > 0.0) else 0.0

    extra = ""
    if m_before is not None and m_after is not None:
        pt0 = find_metric_value(m_before, "loom_serve_server_prefill_computed_tokens_total")
        pt1 = find_metric_value(m_after, "loom_serve_server_prefill_computed_tokens_total")
        ps0 = find_metric_value(m_before, "loom_serve_server_prefill_seconds_total")
        ps1 = find_metric_value(m_after, "loom_serve_server_prefill_seconds_total")
        if None not in (pt0, pt1, ps0, ps1) and (ps1 - ps0) > 0:
            dpt = int(round(pt1 - pt0))
            dps = ps1 - ps0
            extra = f" | metrics_prefill={dpt / dps:.1f} tok/s ({dpt} tok / {dps * 1000.0:.1f}ms)"

    print(
        f"PREFILL[{label}] | ok=1/1 | prompt_tokens={prompt_tok} | completion_tokens={res['completion_tokens']} | "
        f"TTFT={ttft_ms:.1f}ms | eff_prefill={prefill_tok_s:.1f} tok/s{extra}"
    )
    return True


def run_prefill_bench(host, port, model, temperature, timeout):
    """Run ~500-token and ~1000-token prompt prefill tests sequentially (max_tokens=16, B=1)."""
    all_ok = True
    for label, num_paragraphs in (("~500", 5), ("~1000", 10)):
        ok = run_prefill_case(host, port, model, temperature, timeout, label, num_paragraphs)
        all_ok = ok and all_ok
    return all_ok


def parse_batches(raw):
    batches = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        b = int(part)
        if b < 1:
            raise ValueError(f"Batch size must be >= 1, got {b}")
        batches.append(b)
    if not batches:
        raise ValueError("No valid batch sizes specified")
    return batches


def main():
    parser = argparse.ArgumentParser(
        description="Concurrent HTTP SSE benchmark for dsv41-loom-serve (stdlib only)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8241, help="Server port (default: 8241)")
    parser.add_argument(
        "--model",
        default="deepseek-v4.1-flash",
        help="Model id in request JSON (default: deepseek-v4.1-flash)",
    )
    parser.add_argument(
        "--batches",
        default="1,4,8,16",
        help="Comma-separated batch sizes to run (default: 1,4,8,16)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="max_tokens per request (default: 64)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0)",
    )
    parser.add_argument(
        "--prefill-bench",
        action="store_true",
        help="Run ~500-token and ~1000-token prompt prefill benchmarks sequentially (max_tokens=16, B=1)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-request HTTP timeout in seconds (default: 180)",
    )
    args = parser.parse_args()

    try:
        batches = parse_batches(args.batches)
    except ValueError as exc:
        parser.error(str(exc))

    print(
        f"Target: http://{args.host}:{args.port}/v1/chat/completions | "
        f"model={args.model} | max_tokens={args.max_tokens} | temp={args.temperature} | "
        f"batches={batches}"
    )

    all_ok = True
    if args.prefill_bench:
        all_ok = run_prefill_bench(
            args.host, args.port, args.model, args.temperature, args.timeout
        ) and all_ok

    for b in batches:
        ok = run_batch(
            args.host, args.port, args.model, b, args.max_tokens, args.temperature, args.timeout
        )
        all_ok = ok and all_ok

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
