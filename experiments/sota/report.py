"""Statistics, supplement tables and the numbers the paper quotes, from ``plot.py``'s outputs.

    python experiments/sota/plot.py --llm glm-5.3-flash && python experiments/sota/plot.py --llm deepseek-v4.1-flash
    python experiments/sota/report.py

writes ``out/numbers.json`` (every number the paper's comparison paragraph and figure caption
quote; the paper is edited only from this file) and ``out/tables/*.tex`` (the supplement's
tables), and prints the same in readable form.

Tests
-----
GES-Prior against each other method: paired Wilcoxon signed-rank test over the 80 held-out
runs (pairs: same group and sample), two-sided, Holm-adjusted over the eight comparisons of
one LLM. The figure's "tied-best" is a different, per-group test (``plot.ties``), unadjusted
on purpose; it decides only how cells are outlined.

Replay
------
From ``replay.jsonl`` (tag ``main``): requests sent, rate-limit refusals and the time spent
waiting them out, the model id(s) the server reported, the share of fresh answers identical
to the cached one, and the wall-clock span of the replay.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.sota.benchmarks import GROUPS  # noqa: E402
from experiments.sota.run import LLM, LLM_METHODS, OUT_ROOT, out_dir  # noqa: E402

LLMS_REPORTED = ["glm-5.3-flash", "deepseek-v4.1-flash"]
OURS = "GES-Prior"
LABEL = {"GES-Prior": "GES-Prior"}


def holm(p: list) -> list:
    order = np.argsort(p)
    adj, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import wilcoxon
    F = df.pivot_table(index=["dataset", "n", "seed"], columns="method", values="F1", aggfunc="first")
    rows = []
    for m in F.columns:
        if m == OURS:
            continue
        d = (F[OURS] - F[m]).dropna()
        p = 1.0 if np.allclose(d, 0) else float(wilcoxon(F[OURS], F[m], zero_method="zsplit").pvalue)
        rows.append({"method": m, "pairs": len(d), "mean_diff": float(d.mean()), "runs_better": int((d > 1e-12).sum()),
                     "runs_equal": int((d.abs() <= 1e-12).sum()), "runs_worse": int((d < -1e-12).sum()), "p": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(list(out.p))
    return out.sort_values("mean_diff").reset_index(drop=True)


def replay_stats(llm: str, tag: str = "main") -> dict:
    path = out_dir(llm) / "replay.jsonl"
    if not path.exists():
        return {}
    calls, rounds, sessions = [], [], []
    for line in open(path):
        r = json.loads(line)
        if r.get("tag") != tag:
            continue
        (calls if r["kind"] == "call" else rounds if r["kind"] == "round" else sessions).append(r)
    ok = [c for c in calls if c.get("ok")]
    if not ok:
        return {}
    t0 = min(c["t_start"] for c in calls)
    t1 = max(c["t_end"] for c in calls)
    models = pd.Series([c.get("served_model") for c in ok]).value_counts().to_dict()
    return {"requests_ok": len(ok), "requests_failed": len(calls) - len(ok), "rounds": len(rounds),
            "rate_limited": int(sum(c.get("n_limited") or 0 for c in ok)),
            "rate_limit_wait_s": float(sum(c.get("waited") or 0 for c in ok)),
            "latency_median_s": float(np.median([c["latency"] for c in ok])),
            "latency_p95_s": float(np.percentile([c["latency"] for c in ok], 95)),
            "same_answer_share": float(np.mean([bool(c.get("same_answer")) for c in ok])),
            "served_models": {str(k): int(v) for k, v in models.items()},
            "span_hours": (t1 - t0) / 3600, "start": pd.Timestamp(t0, unit="s", tz="Europe/Berlin").isoformat(),
            "end": pd.Timestamp(t1, unit="s", tz="Europe/Berlin").isoformat(),
            "hosts": sorted({s.get("host") for s in sessions}), "cap": sorted({s.get("cap") for s in sessions})}


def tex_escape(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%")


def fmt_t(x: float) -> str:
    if pd.isna(x):
        return "--"
    return f"{x:.2f}" if x < 10 else (f"{x:.1f}" if x < 100 else f"{x:,.0f}".replace(",", "{,}"))


def table_full(s: pd.DataFrame, llm: str) -> str:
    """Per group and method: F1 +- sd, SHD, P, R, C, L_par, L_cap, L_seq, tokens, requests, rounds."""
    lines = [r"\begin{longtable}{@{}ll rrrr rrrr rrr@{}}",
             rf"\caption{{Held-out results with {tex_escape(llm)} (10 runs per cell; times are medians, seconds; "
             r"tokens, requests and rounds are means per run; a round is a batch of requests that need no "
             r"answer from each other).}\\",
             r"\toprule", r"group & method & F1 & SHD & P & R & $C$ & $L_{par}$ & $L_{cap}$ & $L_{seq}$ & tokens "
             r"& req. & rnd. \\",
             r"\midrule\endhead"]
    for ds, n in GROUPS:
        sub = s[(s.dataset == ds) & (s.n == n)].sort_values("F1", ascending=False)
        for k, r in enumerate(sub.itertuples()):
            llm_m = r.method in LLM_METHODS
            lines.append(" & ".join([
                f"{ds}-{n}" if k == 0 else "", tex_escape(LABEL.get(r.method, r.method)),
                f"{r.F1:.3f}$\\pm${r.F1_sd:.3f}", f"{r.SHD:.1f}", f"{r.Precision:.2f}", f"{r.Recall:.2f}",
                fmt_t(r.C), fmt_t(r.L_par) if llm_m else "--", fmt_t(r.L_cap) if llm_m else "--",
                fmt_t(r.L_seq) if llm_m else "--", f"{r.tokens:,.0f}".replace(",", "{,}") if llm_m else "--",
                f"{r.calls:.1f}" if llm_m else "--", f"{r.rounds:.1f}" if llm_m else "--"]) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def table_tests(t: pd.DataFrame, llm: str) -> str:
    lines = [r"\begin{tabular}{@{}l rrrr rr@{}}", r"\toprule",
             r"vs.\ & $\Delta$F1 & better & equal & worse & $p$ & $p_{Holm}$ \\", r"\midrule"]
    for r in t.itertuples():
        lines.append(f"{tex_escape(LABEL.get(r.method, r.method))} & {r.mean_diff:+.3f} & {r.runs_better} & "
                     f"{r.runs_equal} & {r.runs_worse} & {r.p:.2g} & {r.p_holm:.2g} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_selected(llm: str) -> str:
    sel = pd.read_csv(out_dir(llm) / "selected.csv")
    if llm != LLM:
        main = pd.read_csv(out_dir(LLM) / "selected.csv")
        sel = pd.concat([sel[sel.method.isin(LLM_METHODS)], main[~main.method.isin(LLM_METHODS)]])
    def cell(v) -> str:            # distinct values, most often chosen first; a count when < 5 folds
        counts = v.value_counts()
        return " ".join(f"{x:g}" + ("" if c == len(v) else f"({c})") for x, c in counts.items())
    piv = sel.groupby(["method", "dataset", "n"]).value.apply(cell).unstack(["dataset", "n"])
    cols = [(ds, n) for ds, n in GROUPS if (ds, n) in piv.columns]
    lines = [r"\begin{tabular}{@{}l" + "l" * len(cols) + "@{}}", r"\toprule",
             "method & " + " & ".join(f"{ds}-{n}" for ds, n in cols) + r" \\", r"\midrule"]
    for m, r in piv.iterrows():
        lines.append(tex_escape(LABEL.get(m, m)) + " & " + " & ".join(str(r.get(c, "--")) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_replay(stats: dict) -> str:
    """One column per LLM: what its replay sent and what came back."""
    llms = [l for l in LLMS_REPORTED if stats.get(l)]
    rows = [("requests answered", lambda r: f"{r['requests_ok']:,}".replace(",", "{,}")),
            ("requests failed", lambda r: str(r["requests_failed"])),
            ("rounds", lambda r: str(r["rounds"])),
            ("rate-limit refusals (HTTP 429)", lambda r: f"{r['rate_limited']:,}".replace(",", "{,}")),
            ("time waiting them out (s)", lambda r: fmt_t(r["rate_limit_wait_s"])),
            ("latency per request, median (s)", lambda r: f"{r['latency_median_s']:.2f}"),
            ("latency per request, 95th percentile (s)", lambda r: f"{r['latency_p95_s']:.2f}"),
            ("fresh answer equal to the cached one", lambda r: f"{100 * r['same_answer_share']:.0f}\\%"),
            ("model id reported by the API", lambda r: tex_escape(", ".join(r["served_models"]))),
            ("sent (Europe/Berlin)", lambda r: r["start"][:16].replace("T", " ") + "--" + r["end"][11:16]),
            ("concurrent requests ($L_{cap}$)", lambda r: ", ".join(map(str, r["cap"])))]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(llms) + "@{}}", r"\toprule",
             " & " + " & ".join(tex_escape(l) for l in llms) + r" \\", r"\midrule"]
    for name, f in rows:
        lines.append(name + " & " + " & ".join(f(stats[l]) for l in llms) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    numbers, tables = {}, OUT_ROOT / "tables"
    tables.mkdir(exist_ok=True)
    for llm in LLMS_REPORTED:
        o = out_dir(llm)
        if not (o / "summary.csv").exists():
            print(f"{llm}: no summary.csv (run plot.py --llm {llm}); skipped")
            continue
        s, pool, tie = pd.read_csv(o / "summary.csv"), pd.read_csv(o / "pooled.csv"), pd.read_csv(o / "ties.csv")
        df = pd.read_csv(o / "per_run_times.csv")
        tests = paired_tests(df)
        n_tied = tie[tie.tied_best].groupby("method").size().to_dict()
        n_best = tie[tie.is_best].groupby("method").size().to_dict()
        numbers[llm] = {
            "pooled": {r.method: {"F1": round(r.F1, 3), "SHD": round(r.SHD, 1), "T_par": r.T_par, "T_seq": r.T_seq,
                                  "T_cap": r.T_cap, "C": r.C, "calls": round(r.calls, 1), "tokens": round(r.tokens),
                                  "measured": bool(r.measured)}
                       for r in pool.itertuples()},
            # LLM requests per run (mean of the eight group means, like tokens) and rounds per run:
            # a round is a batch of requests that need no answer from each other, so `rounds` is
            # how many times a run must wait for the LLM however many requests it may send at once.
            "llm_requests": {m: {"calls": round(float(s[s.method == m].calls.mean()), 1),
                                 "rounds_median": float(g.rounds.median()), "rounds_min": int(g.rounds.min()),
                                 "rounds_max": int(g.rounds.max())}
                             for m, g in df[df.method.isin(LLM_METHODS)].groupby("method")},
            "rank_by_pooled_F1": list(pool.method),
            "groups_best": {m: int(n_best.get(m, 0)) for m in pool.method},
            "groups_best_or_tied": {m: int(n_tied.get(m, 0)) for m in pool.method},
            "tests_vs_ges_prior": tests.to_dict(orient="records"),
            "replay": replay_stats(llm),
            "all_measured": bool(s.measured.all()),
        }
        (tables / f"full_{llm}.tex").write_text(table_full(s, llm))
        (tables / f"tests_{llm}.tex").write_text(table_tests(tests, llm))
        (tables / f"selected_{llm}.tex").write_text(table_selected(llm))
        print(f"\n=== {llm}")
        print(pool[["method", "F1", "SHD", "C", "T_par", "T_seq", "tokens", "measured"]].round(3).to_string(index=False))
        print("best / best-or-tied groups:", {m: (n_best.get(m, 0), n_tied.get(m, 0)) for m in pool.method})
        print(tests.round(4).to_string(index=False))
        print("replay:", json.dumps(numbers[llm]["replay"], indent=1, default=str))
    (tables / "replay.tex").write_text(table_replay({l: v["replay"] for l, v in numbers.items()}))
    (OUT_ROOT / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
    print(f"\n-> {OUT_ROOT / 'numbers.json'}, {tables}/")


if __name__ == "__main__":
    main()
