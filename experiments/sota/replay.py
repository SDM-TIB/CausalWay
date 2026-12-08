"""Measure the LLM latency of the scored runs by re-sending their exact requests live.

    python experiments/sota/replay.py --count              # how many requests, per method; sends nothing
    ZHIPU_API_KEY=... python experiments/sota/replay.py --cap 8
    DEEPSEEK_API_KEY=... python experiments/sota/replay.py --llm deepseek-v4.1-flash --cap 8

Why a replay, not a live run
----------------------------
A live run would draw new answers, so the graph and its F1 would change with every
measurement. Here the graph (and F1) comes from the cached answers, and the requests that
produced them are sent again, byte for byte, only to measure how long the LLM takes. The
fresh answers are discarded. The latency of one request depends on the answer the model
happens to write this time (GLM always reasons first), which is the variance a user sees too.

What is sent
------------
For every held-out run of an LLM method (``out/heldout.csv``), its trace (``out/runs.jsonl``,
``calls``) lists every request with its round. A round is sent as a whole, all its requests
at once through a pool of ``--cap`` workers, and the round's wall time is measured; rounds
are sent one after another, never two at once, so one round's load does not slow another.
Identical rounds are sent once: GES-Prior asks the same pairs on every sample of a dataset
(the prompts do not contain the data), and LLM-BFS and HyKG-CF ask the same questions on
every sample of a categorical dataset.

Rate-limit refusals (HTTP 429) are waited out and retried. Their waiting time is not part of
a request's latency but is part of its round's wall time, and both are recorded.

Rounds are sent in a random order (``--order-seed``), not method by method: the API's load
changes over the hours a replay takes, and sending one method's rounds together would hand
that drift to one method.

What is recorded
----------------
``out/<llm>/replay.jsonl``, tagged with ``--cap`` and ``--tag``:

* one ``session`` row per invocation: start time, host, LLM settings, cap, order seed,
  library versions;
* one ``call`` row per request: latency, rate-limit waiting, tokens (reasoning tokens where
  the API reports them), finish reason, the model the server says answered
  (``served_model``; the API ids name no snapshot), ``system_fingerprint``, the fresh answer
  (``response``; never used for a graph) and whether it equals the cached one (``same_answer``);
* one ``round`` row per round: its requests, wall time, failures, the methods that use it.
``plot.py`` turns them into, per run,

    L_seq   sum of the request latencies              (one request at a time)
    L_par   sum over rounds of the slowest request    (unbounded concurrency)
    L_cap   sum over rounds of the measured wall time (``--cap`` concurrent requests)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE.parents[1]))

import pandas as pd  # noqa: E402

from experiments.sota.run import CACHE, LLM, LLM_METHODS, out_dir  # noqa: E402

_lock = threading.Lock()


def run_traces(methods=None, llm: str = LLM) -> dict:
    """{(method, run_id, value): [[round, label, store, key, in, out], ...]} of the held-out LLM runs."""
    OUT = out_dir(llm)
    held = pd.read_csv(OUT / "heldout.csv")
    held = held[held.method.isin(methods or LLM_METHODS)]
    want = {(r.method, r.run_id, None if pd.isna(r.value) else float(r.value)) for r in held.itertuples()}
    out = {}
    for line in open(OUT / "runs.jsonl"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("status") != "ok" or "calls" not in r:
            continue
        k = (r["method"], r["run_id"], None if r["value"] is None else float(r["value"]))
        if k in want:
            out[k] = r["calls"]
    missing = want - set(out)
    if missing:
        raise SystemExit(f"{len(missing)} held-out runs have no trace, e.g. {sorted(missing)[:3]}")
    return out


def rounds_of(calls) -> list:
    """[(label, ((store, key), ...)), ...] in round order."""
    by = OrderedDict()
    for rnd, label, store, key, *_ in calls:
        by.setdefault(rnd, (label, []))[1].append((store, key))
    return [(label, tuple(reqs)) for label, reqs in by.values()]


def signature(reqs) -> str:
    return hashlib.sha1(json.dumps(reqs).encode()).hexdigest()[:16]


def plan(traces: dict):
    """Unique rounds to send: {sig: (label, reqs, methods using it)}."""
    rounds = OrderedDict()
    for (m, _, _), calls in traces.items():
        for label, reqs in rounds_of(calls):
            sig = signature(reqs)
            if sig not in rounds:
                rounds[sig] = (label, reqs, set())
            rounds[sig][2].add(m)
    return rounds


def request_of(store: str, key: str):
    """(messages, params, cached answer) of a cached request."""
    if store == "prior":
        rec = json.loads((CACHE / "prior" / f"{key}.json").read_text())
        return [{"role": "user", "content": rec["prompt"]}], {}, rec.get("response")
    rec = json.loads((CACHE / "chat" / key[:2] / f"{key}.json").read_text())
    return rec["messages"], dict(rec.get("params") or {}), rec.get("response")


def _append(path: Path, row: dict) -> None:
    with _lock, open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def send_round(client, sig, label, reqs, cap: int, out: Path, tag: str, methods=()) -> float:
    def one(i_req):
        i, (store, key) = i_req
        messages, params, cached = request_of(store, key)
        t0 = time.time()
        try:
            rep = client.send(messages, params)
            row = {"kind": "call", "sig": sig, "i": i, "store": store, "key": key, "latency": rep.latency,
                   "waited": rep.waited, "n_limited": rep.n_limited, "input": rep.usage.get("input"),
                   "output": rep.usage.get("output"), "reasoning_tokens": rep.reasoning_tokens,
                   "finish_reason": rep.finish_reason, "served_model": rep.served_model,
                   "fingerprint": rep.fingerprint, "same_answer": rep.text == cached, "response": rep.text,
                   "t_start": t0, "t_end": time.time(), "ok": True}
        except Exception as e:                     # recorded, never dropped
            row = {"kind": "call", "sig": sig, "i": i, "store": store, "key": key, "ok": False,
                   "error": f"{type(e).__name__}: {e}", "t_start": t0, "t_end": time.time()}
        _append(out, {**row, "cap": cap, "tag": tag})
        return row

    t0 = time.time()
    with ThreadPoolExecutor(max(1, min(cap, len(reqs)))) as ex:
        rows = list(ex.map(one, enumerate(reqs)))
    wall = time.time() - t0
    _append(out, {"kind": "round", "sig": sig, "label": label, "n": len(reqs), "wall": wall, "cap": cap, "tag": tag,
                  "n_failed": sum(not r["ok"] for r in rows), "t_start": t0, "methods": sorted(methods)})
    return wall


def done_rounds(out: Path, cap: int, tag: str) -> set:
    if not out.exists():
        return set()
    done = set()
    for line in open(out):
        r = json.loads(line)
        if r["kind"] == "round" and r["cap"] == cap and r["tag"] == tag and r["n_failed"] == 0:
            done.add(r["sig"])
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", action="store_true", help="print the number of requests and exit")
    ap.add_argument("--cap", type=int, default=8, help="concurrent requests within a round")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--tag", default="main", help="label of this measurement pass")
    ap.add_argument("--limit", type=int, help="send at most this many rounds (pilot)")
    ap.add_argument("--order-seed", type=int, default=0, help="seed of the random order of the rounds")
    from algs.baselines.chat import LLMS
    ap.add_argument("--llm", default=LLM, choices=list(LLMS))
    a = ap.parse_args()

    traces = run_traces(a.methods, a.llm)
    rounds = plan(traces)
    per_method_runs = Counter(m for m, _, _ in traces)
    per_method_calls, per_method_unique = Counter(), Counter()
    for (m, _, _), calls in traces.items():
        per_method_calls[m] += len(calls)
    for sig, (label, reqs, ms) in rounds.items():
        for m in ms:
            per_method_unique[m] += len(reqs)
    print(f"{'method':14s} {'runs':>5s} {'calls in runs':>14s} {'calls to send':>14s}")
    for m in sorted(per_method_runs):
        print(f"{m:14s} {per_method_runs[m]:5d} {per_method_calls[m]:14d} {per_method_unique[m]:14d}")
    total = sum(len(reqs) for _, reqs, _ in rounds.values())
    print(f"unique rounds {len(rounds)}, requests to send {total} (shared rounds counted once)")
    if a.count:
        return

    import platform
    import random
    from importlib.metadata import version

    from algs.baselines.chat import LiveClient, settings_of
    client = LiveClient(a.llm)
    out = out_dir(a.llm) / "replay.jsonl"
    done = done_rounds(out, a.cap, a.tag)
    todo = sorted(((s, v) for s, v in rounds.items() if s not in done), key=lambda sv: sv[0])
    random.Random(a.order_seed).shuffle(todo)
    if a.limit:
        todo = todo[:a.limit]
    _append(out, {"kind": "session", "t_start": time.time(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "host": "local-client", "platform": platform.platform(), "python": platform.python_version(),
                  "openai": version("openai"), "llm": a.llm, "settings": settings_of(a.llm),
                  "base_url": LLMS[a.llm]["base_url"], "cap": a.cap, "tag": a.tag, "order_seed": a.order_seed,
                  "rounds_total": len(rounds), "rounds_done": len(done), "rounds_to_send": len(todo),
                  "requests_to_send": sum(len(v[1]) for _, v in todo)})
    print(f"{len(done)} rounds already measured at cap {a.cap} ({a.tag}); sending {len(todo)}", flush=True)
    t0 = time.time()
    for k, (sig, (label, reqs, ms)) in enumerate(todo, 1):
        wall = send_round(client, sig, label, reqs, a.cap, out, a.tag, ms)
        print(f"[{k}/{len(todo)}] {'/'.join(sorted(ms)):24s} {label:12s} {len(reqs):4d} requests  "
              f"wall {wall:7.1f}s  elapsed {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
