#!/usr/bin/env python3
"""gate.py: an admission-control proxy that says no at the door.

Sits in front of any OpenAI-compatible server. If more than --max-inflight
requests are already inside, a new one gets 429 immediately instead of
joining a queue it can't get out of in time. Streams responses through
unchanged. Standard library only.

Pick the limit from the SLO, not by feel. On a server that handles one
request at a time with service time S, a request admitted with k others
ahead of it waits at most k * S. To keep TTFT <= T:

    k <= (T - prefill) / S          max-inflight = k + 1

  python3 gate.py --upstream http://localhost:11434 --port 8089 --max-inflight 3
  python3 goodput.py load --url http://localhost:8089 --rate 3.4
"""
from __future__ import annotations

import argparse
import http.server
import threading
import urllib.error
import urllib.request

state = {"inflight": 0, "admitted": 0, "rejected": 0}
lock = threading.Lock()


class Gate(http.server.BaseHTTPRequestHandler):
    upstream = "http://localhost:11434"
    limit = 3

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/gate/stats":
            body = (str(state) + "\n").encode()
            self.send_response(200)
            self.send_header("content-type", "text/plain")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(length)
        with lock:
            if state["inflight"] >= self.limit:
                state["rejected"] += 1
                admitted = False
            else:
                state["inflight"] += 1
                state["admitted"] += 1
                admitted = True
        if not admitted:
            msg = b'{"error":{"message":"server at capacity, retry shortly","type":"overloaded"}}'
            self.send_response(429)
            self.send_header("content-type", "application/json")
            self.send_header("retry-after", "1")
            self.send_header("content-length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        try:
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() in ("content-type", "authorization", "accept")}
            req = urllib.request.Request(self.upstream.rstrip("/") + self.path, data=body, headers=headers)
            try:
                up = urllib.request.urlopen(req, timeout=600)
            except urllib.error.HTTPError as e:
                up = e
            with up:
                self.send_response(up.status if hasattr(up, "status") else up.code)
                self.send_header("content-type", up.headers.get("content-type", "application/json"))
                self.end_headers()  # HTTP/1.0: the body ends when we close
                for line in up:
                    self.wfile.write(line)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with lock:
                state["inflight"] -= 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream", default="http://localhost:11434")
    p.add_argument("--port", type=int, default=8089)
    p.add_argument("--max-inflight", type=int, default=3)
    a = p.parse_args()
    Gate.upstream, Gate.limit = a.upstream, a.max_inflight
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), Gate)
    srv.daemon_threads = True
    print(f"gate on :{a.port} -> {a.upstream}, max in flight {a.max_inflight}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n", state)


if __name__ == "__main__":
    main()
