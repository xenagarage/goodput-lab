# goodput-lab 💋🕶️

Measure an LLM server the way production will judge it: queues, tails and **goodput** (requests per second that meet the SLO), not throughput alone. Standard-library Python, no installs. Works against any OpenAI-compatible streaming server: Ollama, vLLM, SGLang, llama.cpp.

```bash
python3 goodput.py sim                                   # no server needed: queueing theory + the coordinated-omission stall
python3 goodput.py probe  --model qwen3:1.7b             # service time S and capacity 1/S
python3 goodput.py closed --model qwen3:1.7b --workers 4 # how most benchmarks are written
python3 goodput.py sweep  --model qwen3:1.7b --rates 0.7,1.4,1.8,2.0,2.25,2.6,3.4 --capacity 2.26
python3 gate.py --upstream http://localhost:11434 --port 8089 --max-inflight 3 &
python3 goodput.py load --url http://localhost:8089 --model qwen3:1.7b --rate 3.4
./run-all.sh                                             # reproduces everything in results-m5pro/ (~25 min)
```

Default SLO: TTFT ≤ 1 s and TPOT ≤ 50 ms (`--slo-ttft`, `--slo-tpot`). Prompts are about 530 tokens with a unique tag at the front so prefix caches can't flatter the run (`--shared-prefix` to see the flattery). Open-loop runs time every request from its *scheduled* send, so a lagging client can't hide server delay.

## Results: Apple M5 Pro (64 GB), Ollama 0.35.0, Qwen3 1.7B, reasoning off, November 2026

**Same throughput, different night** (closed loop, 30 s each):

| | 1 client | 4 clients |
|---|---|---|
| Throughput | 2.24 req/s | 2.15 req/s |
| TTFT p50 | 79 ms | 1,478 ms |
| SLO met | 100% | 4% |
| Goodput | 2.24 req/s | 0.10 req/s |

**Open-loop sweep, one-at-a-time Ollama** (`sweep-serial.*`): goodput peaks around 1.3 req/s at ρ ≈ 0.64–0.88 and collapses to 0.06 past capacity, while throughput holds at 2.05–2.13. At 3.6 req/s arrived, median TTFT is 22.5 s.

**Same sweep, Ollama with `OLLAMA_NUM_PARALLEL=4`** (`sweep-batch4.*`): goodput tracks arrivals up to 2.5 req/s (TTFT p50 ≈ 100 ms); TPOT rises from 6 to 10–15 ms; at 3.6 req/s only 40% meet the SLO.

**Overload at 1.5× capacity, 60 s** (`overload-*`):

| | Turned away | SLO met | Goodput |
|---|---|---|---|
| No gate | 0 | 1% | 0.03 req/s |
| `gate.py --max-inflight 3` | 93 of 213 | 51% (108 of 120 admitted) | 1.78 req/s |

**Prefix-cache flattery** (`probe*.txt`): TTFT 80 ms with unique prompts, 30 ms with a shared prefix; apparent capacity 2.24 → 2.55 req/s.

**Simulator** (`sim.txt`): M/D/1 theory matches simulation; p99 is 4.4× the service time at 50% load, 24× at 90%, 103× at 98%. A 10 s freeze shows up as 1 slow sample in a closed loop and hurts 78 requests (463 user-seconds) with real arrivals.

Caveats: 60 s runs start from an empty queue, which flatters the tail compared with steady-state theory. Poisson arrivals vary run to run, so tables report the arrival rate actually delivered. The served-request p99 TTFT behind the gate was 1.08 s, slightly over the SLO; use `--max-inflight 2` for a strict SLO.

## Files

- `goodput.py`: probe, closed, load, sweep, sim
- `gate.py`: admission-control proxy (429 when more than N are inside)
- `run-all.sh`: reproduces `results-m5pro/` (starts and stops a second Ollama on :11435)
- `results-m5pro/`: every run, with raw per-request records in the `.json` files
- `CHALLENGES.md`: six cases, from a vLLM sweep on a rented GPU to a published benchmark
- `DEMO.md`: five-minute demo script
