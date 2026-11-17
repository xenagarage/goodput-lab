#!/usr/bin/env python3
"""goodput-lab: measure an LLM server the way production will judge it.

Standard library only. Talks to any OpenAI-compatible streaming endpoint
(Ollama, vLLM, SGLang, llama.cpp server), so the same commands work on a
laptop and on a rented GPU.

Commands
  probe   one request at a time: service time S, TTFT, TPOT, capacity 1/S
  closed  N workers sending back to back, the way most benchmarks do
  load    open-loop Poisson arrivals at a fixed rate; latency is timed from
          the moment each request was *scheduled*, not when it got sent
  sweep   run `load` across rates and print where goodput falls off
  sim     offline: queueing theory vs simulation, and the coordinated-omission
          stall, no server needed

Examples
  python3 goodput.py probe --model qwen3:1.7b
  python3 goodput.py closed --model qwen3:1.7b --workers 1 --duration 60
  python3 goodput.py sweep --model qwen3:1.7b --fractions 0.3,0.6,0.8,0.9,1.0,1.15
  python3 goodput.py sim --service 0.6
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

now = time.perf_counter

# An original passage used as filler so prefill does real work.
PASSAGE = (
    "The rain had been falling on the city for three days and nobody in the "
    "building had mentioned it. The night clerk kept the ledger open at the "
    "same page, as if a number might change if he looked away. Upstairs a "
    "radio played to an empty room. The woman in the grey coat came in at "
    "ten past two, asked for no one, and sat by the window where the neon "
    "turned her reflection red and then white and then red again. She had a "
    "folded receipt in one glove and the patience of someone who already "
    "knew how the evening would end. "
)


def percentile(xs, p):
    """Nearest-rank percentile. p in [0, 100]."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = max(0, min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1))
    return s[k]


def make_prompt(i, words, shared):
    reps = max(1, words // len(PASSAGE.split()))
    body = PASSAGE * reps
    ask = "Continue the story in the same voice. Do not stop early."
    tag = f"Case file {i}-{random.getrandbits(32):08x}."
    # Unique text at the *front* defeats prefix caching; at the back it doesn't.
    return f"{body}\n{ask}\n{tag}" if shared else f"{tag}\n{body}\n{ask}"


# --------------------------------------------------------------------------
# One streamed request
# --------------------------------------------------------------------------

def one_request(a, i, scheduled=None):
    body = {
        "model": a.model,
        "stream": True,
        "max_tokens": a.max_tokens,
        "temperature": 0.8,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": make_prompt(i, a.prompt_words, a.shared_prefix)}],
    }
    if a.no_think:
        body["reasoning_effort"] = "none"
    headers = {"content-type": "application/json"}
    if a.api_key:
        headers["authorization"] = f"Bearer {a.api_key}"
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    t_send = now()
    t0 = scheduled if scheduled is not None else t_send
    stamps, usage, err = [], None, None
    try:
        with urllib.request.urlopen(req, timeout=a.timeout) as r:
            for raw in r:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"].get("completion_tokens")
                ch = obj.get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content"):
                    stamps.append(now())
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        err = f"{type(e).__name__}: {e}"
    t_end = now()
    n = usage or len(stamps)
    rec = {"i": i, "scheduled": t0, "sent": t_send, "send_lag": t_send - t0, "error": err,
           "tokens": n, "e2e": t_end - t0}
    if stamps:
        rec["ttft"] = stamps[0] - t0
        rec["tpot"] = (stamps[-1] - stamps[0]) / max(1, n - 1)
        gaps = [b - a_ for a_, b in zip(stamps, stamps[1:])]
        rec["max_gap"] = max(gaps) if gaps else 0.0
    return rec


def summarise(recs, wall, a):
    ok = [r for r in recs if r and not r["error"] and "ttft" in r]
    bad = len(recs) - len(ok)
    ttft = [r["ttft"] for r in ok]
    tpot = [r["tpot"] for r in ok]
    e2e = [r["e2e"] for r in ok]
    meets = [r for r in ok if r["ttft"] <= a.slo_ttft and r["tpot"] <= a.slo_tpot]
    toks = sum(r["tokens"] for r in ok)
    return {
        "sent": len(recs), "ok": len(ok), "failed": bad, "wall_s": wall,
        "rejected_429": sum(1 for r in recs if r and r["error"] and "429" in r["error"]),
        "throughput_rps": len(ok) / wall if wall else 0.0,
        "tokens_per_s": toks / wall if wall else 0.0,
        "ttft_p50": percentile(ttft, 50), "ttft_p90": percentile(ttft, 90), "ttft_p99": percentile(ttft, 99),
        "tpot_p50": percentile(tpot, 50), "tpot_p99": percentile(tpot, 99),
        "e2e_mean": statistics.fmean(e2e) if e2e else float("nan"),
        "e2e_p50": percentile(e2e, 50), "e2e_p99": percentile(e2e, 99),
        "slo_attainment": len(meets) / len(recs) if recs else 0.0,
        "goodput_rps": len(meets) / wall if wall else 0.0,
        "slo": {"ttft_s": a.slo_ttft, "tpot_s": a.slo_tpot},
    }


def show(title, s):
    print(f"\n{title}")
    print(f"  requests     {s['ok']}/{s['sent']} ok over {s['wall_s']:.1f} s"
          f"   throughput {s['throughput_rps']:.2f} req/s, {s['tokens_per_s']:.0f} tok/s")
    if s["failed"]:
        print(f"  failed       {s['failed']} ({s['rejected_429']} turned away at the door with 429)")
    print(f"  TTFT         p50 {s['ttft_p50']*1e3:7.0f} ms   p90 {s['ttft_p90']*1e3:7.0f} ms   p99 {s['ttft_p99']*1e3:7.0f} ms")
    print(f"  TPOT         p50 {s['tpot_p50']*1e3:7.1f} ms   p99 {s['tpot_p99']*1e3:7.1f} ms")
    print(f"  end to end   mean {s['e2e_mean']:6.2f} s   p50 {s['e2e_p50']:6.2f} s   p99 {s['e2e_p99']:6.2f} s")
    print(f"  SLO          TTFT <= {s['slo']['ttft_s']*1e3:.0f} ms and TPOT <= {s['slo']['tpot_s']*1e3:.0f} ms:"
          f" {s['slo_attainment']*100:.0f}% met, goodput {s['goodput_rps']:.2f} req/s")


def dump(path, payload):
    if path:
        with open(path, "w") as f:
            json.dump(payload, f, indent=1)
        print(f"\nwrote {path}")


# --------------------------------------------------------------------------
# probe / closed / load / sweep
# --------------------------------------------------------------------------

def cmd_probe(a):
    print(f"warming up {a.model} ...")
    one_request(a, -1)
    recs = []
    for i in range(a.n):
        r = one_request(a, i)
        recs.append(r)
        if r["error"]:
            sys.exit(f"request failed: {r['error']}")
        print(f"  #{i}  TTFT {r['ttft']*1e3:6.0f} ms  TPOT {r['tpot']*1e3:5.1f} ms  "
              f"{r['tokens']} tok  total {r['e2e']:.2f} s")
    S = statistics.median(r["e2e"] for r in recs)
    out = {"model": a.model, "service_s": S, "capacity_rps": 1 / S,
           "ttft_s": statistics.median(r["ttft"] for r in recs),
           "tpot_s": statistics.median(r["tpot"] for r in recs),
           "tokens": statistics.median(r["tokens"] for r in recs),
           "cv": statistics.pstdev([r["e2e"] for r in recs]) / statistics.fmean(r["e2e"] for r in recs)}
    print(f"\nservice time S = {S:.3f} s  ->  one-at-a-time capacity 1/S = {1/S:.2f} req/s"
          f"   (spread: CV {out['cv']:.2f})")
    dump(a.json, {"probe": out, "records": recs})


def cmd_closed(a):
    one_request(a, -1)
    recs, lock = [], threading.Lock()
    t_start = now()
    stop_at = t_start + a.duration

    def worker(w):
        k = 0
        while now() < stop_at:
            r = one_request(a, w * 100000 + k)
            k += 1
            with lock:
                recs.append(r)

    th = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(a.workers)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    s = summarise(recs, now() - t_start, a)
    show(f"closed loop, {a.workers} worker(s): each waits for its answer before asking again", s)
    dump(a.json, {"mode": "closed", "workers": a.workers, "summary": s, "records": recs})
    return s


def run_open(a, rate, seed):
    rng = random.Random(seed)
    offsets, t = [], 0.0
    while True:
        t += rng.expovariate(rate)
        if t > a.duration:
            break
        offsets.append(t)
    recs = [None] * len(offsets)
    base = now() + 0.25
    threads = []

    def fire(i, when):
        recs[i] = one_request(a, i, scheduled=when)

    for i, off in enumerate(offsets):
        when = base + off
        d = when - now()
        if d > 0:
            time.sleep(d)
        t_ = threading.Thread(target=fire, args=(i, when), daemon=True)
        t_.start()
        threads.append(t_)
    for t_ in threads:
        t_.join(a.timeout + 5)
    done = [r for r in recs if r]
    last = max((r["scheduled"] + r["e2e"] for r in done), default=base)
    return recs, done, last - base


def cmd_load(a):
    one_request(a, -1)
    recs, done, wall = run_open(a, a.rate, a.seed)
    s = summarise(done, wall, a)
    s["offered_rps"] = a.rate
    show(f"open loop at {a.rate:.2f} req/s (Poisson arrivals, timed from schedule)", s)
    dump(a.json, {"mode": "open", "rate": a.rate, "summary": s, "records": done})
    return s


def cmd_sweep(a):
    if a.rates:
        rates = [float(x) for x in a.rates.split(",")]
    else:
        cap = a.capacity
        if not cap:
            sys.exit("give --rates, or --fractions with --capacity (from `probe`)")
        rates = [round(float(f) * cap, 3) for f in a.fractions.split(",")]
    one_request(a, -1)
    rows = []
    for k, rate in enumerate(rates):
        print(f"\n== offered {rate:.2f} req/s for {a.duration:.0f} s ==", flush=True)
        recs, done, wall = run_open(a, rate, a.seed + k)
        s = summarise(done, wall, a)
        s["offered_rps"] = rate
        if a.capacity:
            s["rho"] = rate / a.capacity
        show(f"open loop at {rate:.2f} req/s", s)
        rows.append({"summary": s, "records": done})
        if a.cooldown:
            time.sleep(a.cooldown)
    print("\n offered   rho   done/s   TTFT p50   TTFT p99   TPOT p50   SLO met   goodput")
    for r in rows:
        s = r["summary"]
        rho = f"{s.get('rho', float('nan')):5.2f}"
        print(f" {s['offered_rps']:6.2f}  {rho}  {s['throughput_rps']:6.2f}  {s['ttft_p50']*1e3:8.0f} ms"
              f" {s['ttft_p99']*1e3:8.0f} ms {s['tpot_p50']*1e3:7.1f} ms  {s['slo_attainment']*100:6.0f}%"
              f"  {s['goodput_rps']:6.2f}")
    dump(a.json, {"mode": "sweep", "model": a.model, "capacity_rps": a.capacity,
                  "max_tokens": a.max_tokens, "prompt_words": a.prompt_words, "rows": rows})


# --------------------------------------------------------------------------
# sim: no server needed
# --------------------------------------------------------------------------

def simulate_queue(rate, service, n, seed, jitter=0.0):
    """Single server, FIFO, Poisson arrivals. Returns per-request latencies."""
    rng = random.Random(seed)
    t, free_at, lat = 0.0, 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        s = service * (1 + rng.uniform(-jitter, jitter)) if jitter else service
        start = max(t, free_at)
        free_at = start + s
        lat.append(free_at - t)
    return lat


def stall_server(service, stall_at, stall_for):
    """Return a function giving when a request that *arrives* at t finishes,
    for a single server that freezes during [stall_at, stall_at + stall_for)."""
    state = {"free": 0.0}

    def serve(t):
        start = max(t, state["free"])
        if stall_at <= start < stall_at + stall_for:
            start = stall_at + stall_for
        elif start < stall_at < start + service:
            pass  # request already in flight finishes, then the stall begins
        state["free"] = start + service
        return state["free"]
    return serve


def cmd_sim(a):
    S = a.service
    print(f"Single server, service time S = {S*1e3:.0f} ms, capacity 1/S = {1/S:.2f} req/s, "
          f"{a.n:,} Poisson arrivals per row\n")
    print("Part 1. How waiting grows with load (M/D/1: Poisson arrivals, fixed service time)")
    print(" load rho   mean latency: theory   simulated     p99 simulated   p99 / S")
    for rho in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]:
        lat = simulate_queue(rho / S, S, a.n, a.seed)
        theory = S + rho * S / (2 * (1 - rho))  # Pollaczek-Khinchine, deterministic service
        p99 = percentile(lat, 99)
        print(f"  {rho:5.2f}        {theory*1e3:9.0f} ms   {statistics.fmean(lat)*1e3:9.0f} ms"
              f"   {p99*1e3:11.0f} ms   {p99/S:6.1f}x")

    print("\nPart 2. The stall nobody's benchmark saw (coordinated omission)")
    dur, stall_at, stall_for = a.sim_duration, a.sim_duration / 2, a.stall
    print(f"  {dur:.0f} s run; the server freezes for {stall_for:.0f} s at t = {stall_at:.0f} s"
          f" (a model reload, a swap, one huge prompt)\n")
    # closed loop: one client, sends the next request when the last returns
    serve = stall_server(S, stall_at, stall_for)
    t, closed = 0.0, []
    while t < dur:
        done = serve(t)
        closed.append(done - t)
        t = done
    # Gil Tene's correction: a closed-loop client meant to send every S seconds
    # should also count the requests it *would* have sent while stuck.
    corrected = []
    for x in closed:
        corrected.append(x)
        k = 1
        while x - k * S > S:
            corrected.append(x - k * S)
            k += 1
    # open loop: real users keep arriving at rho = a.rho whether or not the server is frozen
    serve = stall_server(S, stall_at, stall_for)
    rng, t, opened = random.Random(a.seed), 0.0, []
    while True:
        t += rng.expovariate(a.rho / S)
        if t > dur:
            break
        opened.append(serve(t) - t)
    rng, t, baseline = random.Random(a.seed), 0.0, []
    serve = stall_server(S, -1.0, 0.0)
    while True:
        t += rng.expovariate(a.rho / S)
        if t > dur:
            break
        baseline.append(serve(t) - t)
    print("                          samples     p50       p99      max   hurt by freeze   user-seconds lost")
    hurt_c = sum(1 for x in closed if x > S * 1.5)
    rows = [("closed loop (typical)", closed, hurt_c, sum(x - S for x in closed if x > S * 1.5)),
            ("closed, corrected", corrected, sum(1 for x in corrected if x > S * 1.5),
             sum(x - S for x in corrected if x > S * 1.5))]
    diffs = [x - y for x, y in zip(opened, baseline)]  # same arrivals, with and without the freeze
    rows.append((f"open, rho {a.rho:.1f}, no stall", baseline, 0, 0.0))
    rows.append((f"open, rho {a.rho:.1f}, stall", opened, sum(1 for d in diffs if d > 0.25 * S),
                 sum(d for d in diffs if d > 0)))
    for name, xs, hurt, lost in rows:
        print(f"  {name:22s} {len(xs):7d}  {percentile(xs,50):6.2f} s {percentile(xs,99):7.2f} s"
              f" {max(xs):7.2f} s   {hurt:6d}           {lost:8.0f}")
    print(f"\n  Backlog drain time after a {stall_for:.0f} s freeze at rho {a.rho:.1f}:"
          f" stall x rho / (1 - rho) = {stall_for * a.rho / (1 - a.rho):.0f} s")
    print("\n  The closed-loop client stopped asking while the server was frozen, so it logged"
          "\n  one bad sample. Real arrivals kept coming, queued behind the freeze, and the"
          "\n  backlog kept hurting people long after the server came back.")


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def server_args(q):
        q.add_argument("--url", default="http://localhost:11434")
        q.add_argument("--model", default="qwen3:1.7b")
        q.add_argument("--api-key", default=None)
        q.add_argument("--max-tokens", type=int, default=64)
        q.add_argument("--prompt-words", type=int, default=400)
        q.add_argument("--shared-prefix", action="store_true",
                       help="put the unique tag at the end so a prefix cache can hit")
        q.add_argument("--think", dest="no_think", action="store_false",
                       help="allow reasoning tokens (off by default)")
        q.add_argument("--timeout", type=float, default=300)
        q.add_argument("--slo-ttft", type=float, default=1.0, help="seconds")
        q.add_argument("--slo-tpot", type=float, default=0.05, help="seconds per token")
        q.add_argument("--seed", type=int, default=7)
        q.add_argument("--json", default=None, help="write raw records here")

    q = sub.add_parser("probe"); server_args(q); q.add_argument("--n", type=int, default=8)
    q.set_defaults(fn=cmd_probe)
    q = sub.add_parser("closed"); server_args(q)
    q.add_argument("--workers", type=int, default=1); q.add_argument("--duration", type=float, default=60)
    q.set_defaults(fn=cmd_closed)
    q = sub.add_parser("load"); server_args(q)
    q.add_argument("--rate", type=float, required=True); q.add_argument("--duration", type=float, default=60)
    q.set_defaults(fn=cmd_load)
    q = sub.add_parser("sweep"); server_args(q)
    q.add_argument("--rates", default=None); q.add_argument("--fractions", default="0.3,0.6,0.8,0.9,1.0,1.15")
    q.add_argument("--capacity", type=float, default=None, help="req/s, from probe")
    q.add_argument("--duration", type=float, default=60); q.add_argument("--cooldown", type=float, default=5)
    q.set_defaults(fn=cmd_sweep)
    q = sub.add_parser("sim")
    q.add_argument("--service", type=float, default=0.6, help="seconds per request")
    q.add_argument("--n", type=int, default=200_000)
    q.add_argument("--stall", type=float, default=10.0)
    q.add_argument("--sim-duration", type=float, default=120.0)
    q.add_argument("--rho", type=float, default=0.7, help="open-loop load for part 2")
    q.add_argument("--seed", type=int, default=7)
    q.set_defaults(fn=cmd_sim)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
