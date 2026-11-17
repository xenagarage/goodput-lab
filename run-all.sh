#!/usr/bin/env bash
# Reproduces results-m5pro/*. Needs Ollama on :11434 with qwen3:1.7b pulled.
set -euo pipefail
mkdir -p results-m5pro
M=qwen3:1.7b
RATES=0.7,1.4,1.8,2.0,2.25,2.6,3.4
py() { python3 goodput.py "$@"; }

py probe  --model $M --n 6 --json results-m5pro/probe.json                  | tee results-m5pro/probe.txt
py probe  --model $M --n 6 --shared-prefix --json results-m5pro/probe-shared.json | tee results-m5pro/probe-shared.txt
py closed --model $M --workers 1 --duration 30 --json results-m5pro/closed-1.json | tee results-m5pro/closed-1.txt
py closed --model $M --workers 4 --duration 30 --json results-m5pro/closed-4.json | tee results-m5pro/closed-4.txt
py sweep  --model $M --rates $RATES --capacity 2.26 --duration 60 --json results-m5pro/sweep-serial.json | tee results-m5pro/sweep-serial.txt

# A second Ollama on :11435 that batches up to 4 requests at once.
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4 /Applications/Ollama.app/Contents/Resources/ollama serve >/tmp/goodput-ollama-11435.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
sleep 4
py sweep --url http://127.0.0.1:11435 --model $M --rates $RATES --duration 60 --json results-m5pro/sweep-batch4.json | tee results-m5pro/sweep-batch4.txt
py sim --service 0.442 | tee results-m5pro/sim.txt

# Overload at 1.5x capacity, with and without an admission gate in front.
py load --model $M --rate 3.4 --duration 60 --json results-m5pro/overload-nogate.json | tee results-m5pro/overload-nogate.txt
python3 gate.py --upstream http://localhost:11434 --port 8089 --max-inflight 3 &
GATE=$!
sleep 1
py load --url http://localhost:8089 --model $M --rate 3.4 --duration 60 --json results-m5pro/overload-gate.json | tee results-m5pro/overload-gate.txt
kill $GATE
