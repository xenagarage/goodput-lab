# Cases 🕶️

Work them in order. Each one ends with something written down: a number, a curve, a page. Record hardware, versions, command and raw `--json` for every run.

## 1. The sweep, on a real engine 🖥️

Rent one NVIDIA GPU. Serve a model with vLLM, then point `goodput.py sweep --url http://<host>:8000 --model <name>` at it (add `--think` if the model rejects `reasoning_effort`). Run `vllm bench serve --request-rate R --goodput ttft:1000 tpot:50` at the same rates. Do the two tools agree on goodput? If not, find out why before you trust either.

## 2. The bully 🔪

Build a mixed workload: 90% of prompts around 300 tokens, 10% around 8,000. Sweep vLLM's `--long-prefill-token-threshold` (and `--max-num-batched-tokens`) and plot TTFT p99 of the long prompts against TPOT p99 of everyone else. Pick a setting and write one paragraph defending it with the SLO.

## 3. The cache 💄

Benchmark the same server twice: once with a shared 2,000-token system prompt on every request, once without (`--shared-prefix` is a small version of this). Report the prefix-cache hit rate from the engine's metrics next to each result. Write the benchmark section of a README the way it should always be written.

## 4. The door 🚪

`gate.py` admits by count. Make it admit by *predicted wait*: keep a moving average of recent service times, estimate how long a new request would queue, and reject if that plus prefill would break the TTFT SLO. Then add deadline dropping: requests that have already waited past their deadline are cancelled upstream. Compare goodput under 1.5x overload: no gate, count gate, wait gate.

## 5. The eviction ♠️

Read the preemption path in `vllm/v1/core/sched/scheduler.py` (`_preempt_request`, and the loop that picks `self.running[-1]`). Start vLLM with a deliberately small KV cache (`--gpu-memory-utilization` low, long outputs) and count preemptions in `/metrics` as load rises. Write a one-page explainer with line references.

## 6. The contribution 🌹

Find a performance claim in an engine's issues, docs or a blog post that doesn't state its method (closed or open loop, cache, output length, percentiles). Reproduce it honestly and post the result with your method. That post is a senior artifact.
