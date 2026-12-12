"""Accuracy vs. time of every method: the tables and the figures.

    python experiments/sota/plot.py [--llm glm-5.3-flash] [--cap 8] [--tag main]

writes, into ``out/<llm>/``,

    per_run_times.csv   one row per held-out run: F1, SHD, C, L_seq, L_par, L_cap, tokens, calls
    summary.csv         one row per (group, method): means / medians of the above
    pooled.csv          one row per method over the eight groups (panel a)
    ties.csv            per group, each method's paired test against the group's best (panel b)
    figure.pdf/.png     the paper's figure: (a) pooled time vs. F1, (b) per-group F1 table
    bubble_groups.pdf   one time-vs-F1 panel per group (supplement)

Per held-out run (``out/<llm>/heldout.csv``):

    C      compute time on the cluster node, LLM excluded       (run.py)
    L_seq  sum of the LLM latencies of the run                  (replay.py, one request at a time)
    L_par  sum over the run's rounds of the slowest request     (unbounded concurrency)
    L_cap  sum over the run's rounds of their measured wall time at ``--cap`` concurrent requests

A method's point in a group is its mean held-out F1 at the median of ``C + L_par``. The
median of ``C + L_seq`` (the same calls one after another) and the F1 standard error are
written to the CSVs but not drawn: the figure has no whiskers or error bars. Bubble area is
proportional to the mean number of LLM requests per run (tokens are in the CSVs, not drawn);
data-driven methods send none and are small squares. Colour encodes only the family.

Pooled (panel a): F1 is the mean of the eight group means (every group weighs the same);
time is the geometric mean of the eight group medians (the groups differ by two orders of
magnitude in time, an arithmetic mean would be the largest group's time); requests and tokens
are the mean of the group means.

Ties (panel b): in each group the best mean F1 is outlined, and so is every method whose ten
held-out F1 values are not significantly lower than the best method's (paired Wilcoxon
signed-rank test on the ten samples, two-sided, p >= 0.05; all-zero differences count as a
tie). Unadjusted on purpose: it decides only what "tied" means, generously to every method.

Data-driven methods do not use an LLM; for another LLM than the main one their rows are taken
from the main LLM's folder, so both figures show the same data-driven runs.

Without ``replay.jsonl`` (or for a round it lacks) a run's LLM time is missing: it is plotted
at C alone with a hollow marker, so an unmeasured method can never look fast.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.sota.benchmarks import GROUPS  # noqa: E402
from experiments.sota.replay import rounds_of, run_traces, signature  # noqa: E402
from experiments.sota.run import LLM, LLM_METHODS, out_dir  # noqa: E402

LABEL = {"GES-Prior": "GES-Prior", "GES": "GES", "PC": "PC", "NOTEARS": "NOTEARS", "DAG-GNN": "DAG-GNN", "LLM-BFS": "LLM-BFS", "HyKG-CF": "HyKG-CF",
         "LLM-greedy": "LLM-greedy", "LLM-CD": "LLM-CD"}
SHORT_LLM = {"glm-5.3-flash": "GLM-5.3-Flash", "deepseek-v4.1-flash": "DeepSeek-V4.1-Flash"}
# family colours: the first three slots of the validated categorical palette (all-pairs safe)
FAMILY = {"ours": "#2a78d6", "llm": "#eb6834", "data": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# sequential blue ramp (palette steps 100 ... 650) for the F1 table
SEQ = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]


def family(m: str) -> str:
    return "ours" if m == "GES-Prior" else ("llm" if m in LLM_METHODS else "data")


def group_name(ds: str, n: int) -> str:
    return f"{ds}-{n}"


# ---------------------------------------------------------------------------------------------
# per run
# ---------------------------------------------------------------------------------------------
def replay_times(path: Path, cap: int, tag: str):
    """({sig: {i: latency}}, {sig: round wall}) at one cap / tag."""
    lat, wall = defaultdict(dict), {}
    if not path.exists():
        return {}, {}
    for line in open(path):
        r = json.loads(line)
        if r.get("cap") != cap or r.get("tag") != tag:
            continue
        if r["kind"] == "call" and r.get("ok"):
            lat[r["sig"]][r["i"]] = r["latency"]
        elif r["kind"] == "round" and r["n_failed"] == 0:
            wall[r["sig"]] = r["wall"]
    return lat, wall


def held_out(llm: str) -> pd.DataFrame:
    held = pd.read_csv(out_dir(llm) / "heldout.csv")
    if llm != LLM:
        main = pd.read_csv(out_dir(LLM) / "heldout.csv")
        held = pd.concat([held[held.method.isin(LLM_METHODS)], main[~main.method.isin(LLM_METHODS)]],
                         ignore_index=True)
    return held


def per_run(llm: str, cap: int, tag: str) -> pd.DataFrame:
    held = held_out(llm)
    # a list, not .map(): pandas turns None back into NaN in a float column
    held["value_key"] = pd.Series([None if pd.isna(v) else float(v) for v in held.value], dtype=object,
                                  index=held.index)
    lat, wall = replay_times(out_dir(llm) / "replay.jsonl", cap, tag)
    traces = run_traces(llm=llm) if (held.method.isin(LLM_METHODS)).any() else {}
    rows = []
    for r in held.itertuples():
        row = {"method": r.method, "dataset": r.dataset, "n": r.n, "seed": r.seed, "F1": r.F1, "SHD": r.SHD,
               "Precision": r.Precision, "Recall": r.Recall, "value": r.value, "C": r.t_compute,
               "tokens": (r.input_tokens or 0) + (r.output_tokens or 0) if r.method in LLM_METHODS else 0.0,
               "L_seq": 0.0, "L_par": 0.0, "L_cap": 0.0, "rounds": 0, "calls": 0, "measured": True}
        if r.method in LLM_METHODS:
            calls = traces[(r.method, r.run_id, r.value_key)]
            rnds = rounds_of(calls)
            row["rounds"], row["calls"] = len(rnds), len(calls)
            for _, reqs in rnds:
                sig = signature(reqs)
                ls = lat.get(sig, {})
                if len(ls) != len(reqs) or sig not in wall:
                    row["measured"] = False
                    continue
                row["L_seq"] += sum(ls.values())
                row["L_par"] += max(ls.values())
                row["L_cap"] += wall[sig]
        rows.append(row)
    df = pd.DataFrame(rows)
    df["T_par"] = df.C + df.L_par
    df["T_seq"] = df.C + df.L_seq
    df["T_cap"] = df.C + df.L_cap
    return df


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["dataset", "n", "method"])
    s = g.agg(F1=("F1", "mean"), F1_sd=("F1", "std"), SHD=("SHD", "mean"), SHD_sd=("SHD", "std"),
              Precision=("Precision", "mean"), Recall=("Recall", "mean"), C=("C", "median"),
              L_par=("L_par", "median"), L_cap=("L_cap", "median"), L_seq=("L_seq", "median"),
              T_par=("T_par", "median"), T_cap=("T_cap", "median"), T_seq=("T_seq", "median"),
              tokens=("tokens", "mean"), calls=("calls", "mean"), rounds=("rounds", "mean"),
              runs=("F1", "size"), measured=("measured", "all")).reset_index()
    s["F1_se"] = s.F1_sd / np.sqrt(s.runs)
    return s


def pooled(s: pd.DataFrame) -> pd.DataFrame:
    geo = lambda x: float(np.exp(np.mean(np.log(np.maximum(x, 1e-3)))))
    out = []
    for m, sub in s.groupby("method"):
        out.append({"method": m, "groups": len(sub), "F1": sub.F1.mean(),
                    "F1_se": float(np.sqrt((sub.F1_se ** 2).sum()) / len(sub)), "SHD": sub.SHD.mean(),
                    "C": geo(sub.C), "T_par": geo(sub.T_par), "T_seq": geo(sub.T_seq), "T_cap": geo(sub.T_cap),
                    "calls": sub.calls.mean(), "tokens": sub.tokens.mean(),
                    "measured": bool(sub.measured.all())})
    return pd.DataFrame(out).sort_values("F1", ascending=False).reset_index(drop=True)


def ties(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Per group: each method's mean F1, the group's best method, and the paired test against it."""
    from scipy.stats import wilcoxon
    out = []
    for (ds, n), sub in df.groupby(["dataset", "n"]):
        F = sub.pivot_table(index="seed", columns="method", values="F1", aggfunc="first")
        best = F.mean().idxmax()
        for m in F.columns:
            d = (F[best] - F[m]).dropna()
            if m == best or np.allclose(d, 0):
                p = 1.0
            else:
                p = float(wilcoxon(F[best], F[m], zero_method="zsplit").pvalue)
            out.append({"dataset": ds, "n": n, "method": m, "F1": F[m].mean(), "best": best, "p_vs_best": p,
                        "is_best": m == best, "tied_best": m == best or p >= alpha})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "font.family": "sans-serif"})
    return plt


def _place_labels(fig, labels, fontsize=6.5, avoid=()) -> None:
    """Greedy label placement around each marker.

    Every marker and every time whisker is an obstacle; a label takes the first position
    (right, left, above, below, then the diagonals, then the same further out) whose box
    overlaps no obstacle and no label placed before it. Offsets grow with the marker's
    radius, so a label never sits on its own bubble. ``avoid`` are further artists (a legend)
    that no label may cover."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()                           # fixes limits and layout, so data -> display is final
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    obstacles = []
    for ax, _, x, y, _, r, x_end in labels:
        cx, cy = ax.transData.transform((x, y))
        obstacles.append(Bbox.from_extents(cx - r * px, cy - r * px, cx + r * px, cy + r * px))
        if x_end is not None:
            ex, _ = ax.transData.transform((x_end, y))
            obstacles.append(Bbox.from_extents(cx + r * px, cy - 2 * px, ex + 3 * px, cy + 2 * px))
    obstacles += [a.get_window_extent(renderer) for a in avoid]
    placed = []
    for ax, text, x, y, fam, r, _ in sorted(labels, key=lambda l: (l[4] != "ours", -l[3])):
        g = r + 2
        offsets = [(g, 0, "left", "center"), (-g, 0, "right", "center"), (0, g, "center", "bottom"),
                   (0, -g, "center", "top"), (g, r, "left", "bottom"), (g, -r, "left", "top"),
                   (-g, r, "right", "bottom"), (-g, -r, "right", "top")]
        offsets += [(dx * 1.6 + np.sign(dx) * 4, dy * 1.6 + np.sign(dy) * 4, ha, va) for dx, dy, ha, va in offsets]
        inside = ax.get_window_extent(renderer)
        best = None                             # (overlap, offset): fallback when no slot is free
        for dx, dy, ha, va in offsets:
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=fontsize, color=INK, fontweight="bold" if fam == "ours" else "normal", zorder=6)
            bb = t.get_window_extent(renderer).expanded(1.03, 1.05)
            t.remove()
            if not (inside.x0 <= bb.x0 and bb.x1 <= inside.x1 + 4 * px and inside.y0 <= bb.y0 and bb.y1 <= inside.y1):
                continue
            hit = sum(max(0, min(bb.x1, o.x1) - max(bb.x0, o.x0)) * max(0, min(bb.y1, o.y1) - max(bb.y0, o.y0))
                      for o in placed + obstacles)
            if best is None or hit < best[0]:
                best = (hit, (dx, dy, ha, va), bb)
            if hit == 0:
                break
        dx, dy, ha, va = best[1] if best else (r + 2, 0, "left", "center")
        t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        fontsize=fontsize, color=INK, fontweight="bold" if fam == "ours" else "normal", zorder=6)
        placed.append(t.get_window_extent(renderer))


def _bubbles(ax, rows, area, labels):
    """One marker per method: no whiskers, no error bars (the user's call, 2026-12-06).
    The sequential time and the F1 spread are in summary.csv / pooled.csv and in the text."""
    for r in rows.itertuples():
        fam = family(r.method)
        c = FAMILY[fam]
        x = max(r.T_par, 1e-2)
        if fam == "data":
            size = 26
            ax.scatter([x], [r.F1], s=size, marker="s", color=c, edgecolors="white", linewidths=1.0, zorder=3)
        else:
            size = area(r.calls)
            filled = bool(r.measured)
            ax.scatter([x], [r.F1], s=size, marker="o", color=c if filled else "white",
                       alpha=0.85 if filled else 1.0, edgecolors="white" if filled else c,
                       linewidths=1.0, zorder=4 if fam == "ours" else 3)
        labels.append((ax, LABEL.get(r.method, r.method), x, r.F1, fam, np.sqrt(size) / 2, None))


def _axes(ax, xlabel="time per run (s, log scale)"):
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel(xlabel)


REQUEST_KEYS = (10, 50, 200)


def _area(cmax: float, scale: float):
    """Marker area (pt^2) proportional to LLM requests per run; a floor keeps one request visible."""
    return lambda calls: 6 + scale * calls / cmax


def _size_handles(area, cmax):
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="o", ls="", color="#bdbcb7", markeredgecolor="white", ms=np.sqrt(area(c)),
                   label=f"{c}") for c in REQUEST_KEYS if c <= cmax * 1.5]


def _size_key(ax, area, cmax, fontsize=5.6, margin=2.0):
    """Bubble-size key drawn in the top-right corner of ``ax``; returns its axes (an obstacle
    for the labels).

    A legend centres each marker in its own row, so a key with a 15 pt marker becomes a tall
    box. Here the circles stand on one baseline with their counts beneath, the way a reader
    compares areas, inside a light rounded box with one line of title. The circles are drawn
    as outlines so they are not read as methods. Everything is laid out in points."""
    from matplotlib.patches import Circle, FancyBboxPatch
    fig = ax.figure
    keys = [c for c in REQUEST_KEYS if c <= cmax * 1.5]
    diam = [float(np.sqrt(area(c))) for c in keys]           # scatter s = diameter**2 (pt^2)
    renderer = fig.canvas.get_renderer()
    pt = 72.0 / fig.dpi
    def width(text):
        t = fig.text(0, 0, text, fontsize=fontsize, linespacing=1.0)
        w = t.get_window_extent(renderer).width * pt
        t.remove()
        return w
    title = "LLM requests\nper run"                        # two lines: the key stays narrow
    slots = [max(d, width(str(c))) for d, c in zip(diam, keys)]
    gap, pad = 4.0, 3.5
    row = sum(slots) + gap * (len(keys) - 1)
    W = max(row, width(title)) + 2 * pad
    H = pad + 2 * fontsize + 2.5 + max(diam) + 1.5 + fontsize + pad - 1.0
    fw, fh = fig.get_size_inches() * 72
    bb = ax.get_position()
    aw, ah = bb.width * fw, bb.height * fh
    kax = ax.inset_axes([1 - (W + margin) / aw, 1 - (H + margin) / ah, W / aw, H / ah])
    kax.set_xlim(0, W)
    kax.set_ylim(0, H)
    kax.axis("off")
    kax.set_zorder(5)
    kax.add_patch(FancyBboxPatch((0, 0), W, H, boxstyle="round,pad=0,rounding_size=3.5",
                                 fc="#f6f5f2", ec="none", clip_on=False))
    kax.text(W / 2, H - pad + 0.5, title, ha="center", va="top", fontsize=fontsize, color=INK2,
             linespacing=1.0)
    base = pad - 1.0 + fontsize + 1.5                        # circles stand here, counts below
    x = (W - row) / 2
    for c, d, sw in zip(keys, diam, slots):
        cx = x + sw / 2
        kax.add_patch(Circle((cx, base + d / 2), d / 2, fc="white", ec="#8d8c88", lw=0.6))
        kax.text(cx, base - 1.5, str(c), ha="center", va="top", fontsize=fontsize, color=INK2)
        x += sw + gap
    return kax


def _family_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="o", ls="", color=FAMILY["ours"], ms=6, label="GES-Prior"),
            Line2D([], [], marker="o", ls="", color=FAMILY["llm"], ms=6, label="LLM-based"),
            Line2D([], [], marker="s", ls="", color=FAMILY["data"], ms=4.5, label="data-driven")]


def plot_groups(s: pd.DataFrame, path: Path, methods) -> None:
    plt = _style()
    groups = [(ds, n) for ds, n in GROUPS if ((s.dataset == ds) & (s.n == n)).any()]
    ncol = min(2, len(groups))
    nrow = -(-len(groups) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 2.25 * nrow + 0.3), sharey=True, squeeze=False)
    for extra in axes.ravel()[len(groups):]:
        extra.set_visible(False)
    axes = axes.ravel()
    cmax = max(s.calls.max(), 1.0)
    area = _area(cmax, 300)
    labels = []
    for ax, (ds, n) in zip(axes, groups):
        _bubbles(ax, s[(s.dataset == ds) & (s.n == n) & s.method.isin(methods)], area, labels)
        _axes(ax)
        ax.set_title(f"{ds} (n = {n})", fontsize=7.5, color=INK)
    for ax in axes[::ncol]:
        ax.set_ylabel("F1 (held-out)")
    axes[0].set_ylim(0, 1.0)
    sizes = _size_handles(area, cmax)
    fig.legend(handles=_family_handles() + sizes, loc="lower center", ncol=3 + len(sizes), frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, -0.005), columnspacing=1.4, handletextpad=0.6,
               title=None)
    fig.text(0.5, -0.02, "bubble area: LLM requests per run", ha="center", va="top", fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _place_labels(fig, labels, 6)               # last: it needs the final axes geometry
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_main(s: pd.DataFrame, pool: pd.DataFrame, tie: pd.DataFrame, path: Path, llm: str) -> None:
    """(a) pooled time vs. F1; (b) per-group F1 table, best and tied-best outlined.

    Laid out for a full-width figure* of 7 in at 1.6 in tall: the request-size key sits inside
    (a), in the corner no method reaches (slow and accurate), and the families are named in the
    caption, so the figure needs no legend row. The LLM is named in the caption, not here."""
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(7.0, 1.6))
    fig.subplots_adjust(left=0.055, right=0.905, top=0.88, bottom=0.2)   # before labels are placed
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.32], wspace=0.07)
    ax = fig.add_subplot(gs[0])
    cmax = max(pool.calls.max(), 1.0)
    area = _area(cmax, 230)
    labels = []
    _bubbles(ax, pool, area, labels)
    _axes(ax, "time per run (s, log scale)")
    ax.xaxis.labelpad = 1
    ax.set_ylabel("mean F1", labelpad=2)
    lo = max(0.0, np.floor((pool.F1.min() - 0.04) * 10) / 10)
    ax.set_ylim(lo, min(1.0, np.ceil((pool.F1.max() + 0.06) * 10) / 10))
    lx = ax.get_xlim()
    ax.set_xlim(lx[0], lx[1] * 1.6)            # room for labels of the slowest methods
    ax.tick_params(pad=1.5, length=2)
    ax.set_title("(a) accuracy vs. time, 8 groups pooled", fontsize=7, color=INK, loc="left", pad=3)

    # (b) table
    axt = fig.add_subplot(gs[1])
    groups = [(ds, n) for ds, n in GROUPS if ((s.dataset == ds) & (s.n == n)).any()]
    order = list(pool.method)
    M = np.full((len(order), len(groups) + 1), np.nan)
    for i, m in enumerate(order):
        for j, (ds, n) in enumerate(groups):
            v = s[(s.method == m) & (s.dataset == ds) & (s.n == n)].F1
            if len(v):
                M[i, j] = float(v.iloc[0])
        M[i, -1] = float(pool[pool.method == m].F1.iloc[0])
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    axt.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, m in enumerate(order):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            dark = v > 0.62
            axt.text(j, i, f"{v:.2f}".lstrip("0") if v < 1 else "1.0", ha="center", va="center", fontsize=5.6,
                     color="white" if dark else INK, fontweight="bold" if family(m) == "ours" else "normal")
            if j < len(groups):
                ds, n = groups[j]
                t = tie[(tie.dataset == ds) & (tie.n == n) & (tie.method == m)]
                if len(t) and bool(t.tied_best.iloc[0]):
                    best = bool(t.is_best.iloc[0])
                    axt.add_patch(Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, fill=False, ec=INK,
                                            lw=1.0 if best else 0.55, ls="-" if best else (0, (2, 1)), zorder=3))
    axt.axvline(len(groups) - 0.5, color="white", lw=2.0)
    axt.set_xticks(range(M.shape[1]))
    axt.set_xticklabels([f"{ds}\n{n}" for ds, n in groups] + ["mean"], fontsize=5.6, linespacing=0.95)
    axt.set_yticks(range(len(order)))
    axt.set_yticklabels([LABEL.get(m, m) for m in order], fontsize=6)
    for lab, m in zip(axt.get_yticklabels(), order):
        lab.set_fontweight("bold" if family(m) == "ours" else "normal")
    axt.yaxis.tick_right()
    axt.tick_params(length=0, pad=1.5)
    for sp in axt.spines.values():
        sp.set_visible(False)
    axt.set_title("(b) held-out F1 per group", fontsize=7, color=INK, loc="left", pad=3)

    # (a) carries an x-axis label below its tick labels, (b) only tick labels: raise the bottom of
    # (a) until both panels end on one line. The top stays, so the two titles stay level. The key
    # and the labels are placed after this, as they depend on the final axes box.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    lift = (axt.get_tightbbox(renderer).y0 - ax.get_tightbbox(renderer).y0) / fig.bbox.height
    if lift > 0:
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 + lift, pos.width, pos.height - lift])
    key = _size_key(ax, area, cmax)             # top-right: no method is slow and accurate
    _place_labels(fig, labels, 6, avoid=[key])
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main() -> None:
    from algs.baselines.chat import LLMS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default=LLM, choices=list(LLMS))
    ap.add_argument("--cap", type=int, default=8)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--methods", nargs="*")
    a = ap.parse_args()
    out = out_dir(a.llm)
    df = per_run(a.llm, a.cap, a.tag)
    s = summarise(df)
    pool = pooled(s)
    tie = ties(df)
    df.to_csv(out / "per_run_times.csv", index=False)
    s.to_csv(out / "summary.csv", index=False)
    pool.to_csv(out / "pooled.csv", index=False)
    tie.to_csv(out / "ties.csv", index=False)
    cols = ["dataset", "n", "method", "F1", "F1_se", "C", "L_par", "L_cap", "L_seq", "tokens", "calls", "rounds",
            "measured"]
    print(s[cols].round(3).to_string(index=False))
    print(pool.round(3).to_string(index=False))
    n_best = tie[tie.tied_best].groupby("method").size().reindex(pool.method).fillna(0).astype(int)
    print("best or tied-best in groups:\n" + n_best.to_string())
    plot_groups(s, out / "bubble_groups", a.methods or list(OrderedDict.fromkeys(s.method)))
    plot_main(s, pool, tie, out / "figure", a.llm)


if __name__ == "__main__":
    main()
