# Five-minute demo 🎤

## 0. Frame (30 s) 🕶️

> "Every serving benchmark you've seen reports throughput. I'll show why that number can stay pretty while users suffer, and what to measure instead."

## 1. The lie (1 min) 💋

```bash
python3 goodput.py closed --workers 1 --duration 20
python3 goodput.py closed --workers 4 --duration 20
```

"Throughput: about the same. SLO met: 100% versus 4%. The benchmark slowed its own demand to match the server, so it couldn't see the line."

## 2. The theory (1 min) 🥀

`python3 goodput.py sim --service 0.442`

"Formula and simulation agree on the mean. Now the p99 column: 4× the work at half load, 24× at 90%, 100× at 98%. That's why headroom isn't waste."

## 3. The truth (1.5 min) 🌹

Show `results-m5pro/sweep-serial.txt` (or Figure 2 in the essay).

"Throughput climbs and holds at about 2.1. Goodput peaks around 1.3 and falls to 0.06. That's the number I'd plan capacity with. With batching on, the wall moves right, to about 2.5, and doesn't disappear."

## 4. The fix (1 min) 🚪

```bash
python3 gate.py --max-inflight 3 &
python3 goodput.py load --url http://localhost:8089 --rate 3.4 --duration 30
```

"Refusing almost half at the door took goodput from 0.03 to 1.78 a second. The limit came from the SLO: k × S + prefill ≤ 1 s."

## 5. Close (30 s) 🖤

> "Not how fast. How fast for whom, at what load, measured how, and how many were turned away."

## Questions ❓

- **"Isn't refusing worse than being slow?"** Past capacity, slow requests are mostly abandoned ones that still burned GPU time. A fast 429 can be retried or routed elsewhere.
- **"Real engines batch."** Batching moves the wall; it doesn't remove it. See `sweep-batch4.txt`.
- **"Why Poisson?"** Independent users are the honest default. Real traffic is burstier, which makes everything worse (`vllm bench serve --burstiness`).
- **"Why not vLLM's benchmark?"** Use it, with `--request-rate` and `--goodput ttft:1000 tpot:50`. This one is small enough to read in a sitting.
