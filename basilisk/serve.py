#!/usr/bin/env python3
"""Local web server for the viewer: starts Basilisk runs from the Setup tab.

    .venv/bin/python basilisk/serve.py [--port 8080]
    .venv/bin/python basilisk/serve.py --remote user@host --remote-python path/to/venv/bin/python

With --remote, runs can also go to another computer over ssh (key login) and rsync. The code is
copied to --remote-dir there, and the results come back here. A run ends if the connection drops.

    GET  /api/config               config/sim.cfg
    GET  /api/engines              where runs can go
    POST /api/plan                 body: configuration -> imaging windows and passes (no simulation)
    POST /api/run?where=&name=     body: configuration -> {id}
    GET  /api/runs                 running and saved runs
    POST /api/cancel?id=           stop a run
    GET  /runs/<id>/<file>         a file of a saved run

Runs are saved in output_bsk/<id>/. The newest finished run is also written to
viewer/sim_data_bsk.js, which the page loads first. The server listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VIEWER, OUT = os.path.join(ROOT, "viewer"), os.path.join(ROOT, "output_bsk")
DATA = "sim_data_bsk.js"
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
MAX_RUNNING = 6
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30"]
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,80}")

jobs: dict[str, "Job"] = {}
lock = threading.Lock()


class Job(threading.Thread):
    """One Basilisk run, here or on the remote computer."""
    def __init__(self, id_, where, text, remote):
        super().__init__(daemon=True)
        self.id, self.where, self.remote = id_, where, remote
        self.dir = os.path.join(OUT, id_)
        self.state, self.note, self.frac, self.t0 = "running", "starting", 0.0, time.time()
        self.proc, self.cancelled, self.tail = None, False, []
        os.makedirs(self.dir)
        with open(os.path.join(self.dir, "sim.cfg"), "w") as f:
            f.write(text)

    def info(self):
        return dict(id=self.id, where=self.where, state=self.state, note=self.note, frac=self.frac,
                    elapsed_s=round(time.time() - self.t0))

    def call(self, cmd):
        """Runs a command, reads its progress lines, and returns the exit code."""
        with lock:
            if self.cancelled:
                return -1
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, errors="replace", env=ENV, cwd=ROOT)
        with open(os.path.join(self.dir, "log.txt"), "a") as log:
            for line in self.proc.stdout:
                line = line.rstrip()
                log.write(line + "\n")
                self.tail = (self.tail + [line])[-6:] if line else self.tail
                m = re.match(r"\[run\]\s+([\d.]+) h / ([\d.]+) h\s+(.*?)\s+SoC", line)
                if m:
                    self.frac = float(m[1]) / float(m[2])
                    self.note = f"{float(m[1]):.0f} of {float(m[2]):.0f} h simulated"
        return self.proc.wait()

    def steps(self):
        rel = f"output_bsk/{self.id}"
        args = ["-u", "basilisk/run.py", f"{rel}/sim.cfg", "--out", rel, "--viewer", f"{rel}/{DATA}"]
        if self.where == "local":
            return [("simulating", ["nice", "-n", "5", sys.executable, *args])]
        host, rdir, py = self.remote.remote, self.remote.remote_dir, self.remote.remote_python
        e = ["-e", " ".join(SSH)]
        # -tt: the remote run gets a hang-up signal, and stops, when the local ssh ends
        return [("copying the code", ["rsync", "-a", *e, "--exclude", "__pycache__", "basilisk", "src", f"{host}:{rdir}/"]),
                ("copying the configuration", ["rsync", "-a", "--mkpath", *e, self.dir + "/", f"{host}:{rdir}/{rel}/"]),
                ("simulating", [*SSH, "-tt", host, f"cd {rdir} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
                                f"exec nice -n 5 {py} {' '.join(args)}"]),
                ("fetching the results", ["rsync", "-a", *e, "--exclude", "log.txt", f"{host}:{rdir}/{rel}/", self.dir + "/"])]

    def run(self):
        try:
            for note, cmd in self.steps():
                self.note = note
                if self.call(cmd) != 0:
                    break
            else:
                shutil.copyfile(os.path.join(self.dir, DATA), os.path.join(VIEWER, DATA))
                self.state, self.note, self.frac = "done", "", 1.0
                return
            self.state = "cancelled" if self.cancelled else "failed"
            self.note = "" if self.cancelled else (self.tail or ["no output"])[-1]
        except Exception as e:  # noqa: BLE001  (shown in the page)
            self.state, self.note = "failed", str(e)

    def cancel(self):
        with lock:
            self.cancelled = True
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()


def saved_runs():
    """Finished runs in output_bsk/, newest first."""
    out = []
    for d in os.listdir(OUT) if os.path.isdir(OUT) else []:
        p = os.path.join(OUT, d, DATA)
        if os.path.isfile(p) and ID_RE.fullmatch(d) and not (d in jobs and jobs[d].state == "running"):
            out.append(dict(id=d, state="done", saved=os.path.getmtime(p)))
    return sorted(out, key=lambda r: -r["saved"])


def make_plan(text):
    """Imaging windows and passes for a configuration, from run.py --plan."""
    p = subprocess.run([sys.executable, os.path.join(HERE, "run.py"), "/dev/stdin", "--plan"], input=text, text=True,
                       capture_output=True, env=ENV, cwd=ROOT, timeout=120)
    if p.returncode:
        raise ValueError((p.stderr.strip().splitlines() or ["the planner failed"])[-1])
    return json.loads(p.stdout.strip().splitlines()[-1])


class Handler(SimpleHTTPRequestHandler):
    opts = None
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".glb": "model/gltf-binary"}

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def reply(self, obj, code=200):
        b = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8" if isinstance(obj, str) else "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def allowed(self):
        """Only pages served by this server may use the API (no other web site, no rebound host name)."""
        host = self.headers.get("Host", "")
        ok = host.split(":")[0] in ("127.0.0.1", "localhost") and self.headers.get("Origin") in (None, f"http://{host}")
        if not ok:
            self.reply(dict(error="not allowed"), 403)
        return ok

    def translate_path(self, path):
        m = re.fullmatch(r"/runs/([A-Za-z0-9_-]{1,80})/([A-Za-z0-9_.-]+)", urlparse(path).path)
        if m and m[2] not in (".", ".."):
            return os.path.join(OUT, m[1], m[2])
        return super().translate_path(path)

    def do_GET(self):
        if not self.allowed():
            return
        path = urlparse(self.path).path
        if path == "/api/config":
            with open(self.opts.config) as f:
                self.reply(f.read())
        elif path == "/api/engines":
            e = [dict(id="local", name="This computer")]
            if self.opts.remote:
                e.append(dict(id="remote", name=self.opts.remote_name or self.opts.remote.split("@")[-1]))
            self.reply(e)
        elif path == "/api/runs":
            live = [j.info() for j in jobs.values() if j.state != "done"]
            self.reply(live[::-1] + saved_runs())
        else:
            super().do_GET()

    def do_POST(self):
        if not self.allowed():
            return
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1 << 20:
            return self.reply(dict(error="configuration too large"), 413)
        text = self.rfile.read(n).decode()
        try:
            if u.path == "/api/plan":
                self.reply(make_plan(text))
            elif u.path == "/api/run":
                where = q.get("where", "local")
                if where not in ("local", "remote") or (where == "remote" and not self.opts.remote):
                    raise ValueError("no such engine")
                name = re.sub(r"[^A-Za-z0-9_-]+", "-", q.get("name", "")).strip("-")[:48] or "run"
                make_plan(text)      # reports a wrong configuration now, not after the start
                with lock:
                    if sum(j.state == "running" for j in jobs.values()) >= MAX_RUNNING:
                        raise ValueError(f"{MAX_RUNNING} runs are in progress; wait for one to finish")
                    id_, k = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}", 2
                    while os.path.exists(os.path.join(OUT, id_)):
                        id_, k = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}-{k}", k + 1
                    job = jobs[id_] = Job(id_, where, text, self.opts)
                job.start()
                self.reply(dict(id=id_))
            elif u.path == "/api/cancel":
                if q.get("id") not in jobs:
                    raise ValueError("no such run")
                jobs[q["id"]].cancel()
                self.reply(dict(ok=True))
            else:
                self.reply(dict(error="not found"), 404)
        except (ValueError, subprocess.TimeoutExpired) as e:
            self.reply(dict(error=str(e)), 400)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "sim.cfg"))
    ap.add_argument("--remote", help="user@host for runs on another computer")
    ap.add_argument("--remote-name", help="name of that computer in the page")
    ap.add_argument("--remote-dir", default="anantsat_sim", help="folder there, relative to the home folder")
    ap.add_argument("--remote-python", default="python3", help="Python with Basilisk there, absolute or ~/path")
    Handler.opts = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", Handler.opts.port),
                              lambda *a: Handler(*a, directory=VIEWER))
    print(f"Mission simulator:  http://127.0.0.1:{Handler.opts.port}/   (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        for j in jobs.values():
            j.cancel()


if __name__ == "__main__":
    main()
