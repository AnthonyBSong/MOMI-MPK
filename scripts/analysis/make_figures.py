# Figures of the --mem-opt benchmark, in the black-and-white style of ece4950-defense.pdf (figstyle.py). No GPU.
# Usage: python make_figures.py <MMDDYY> [out_dir, default figures/]      -> <name>.pdf and <name>.png
# Reads experiments/mem_opt_bench/tables/*.csv (scripts/analysis/mem_opt_bench.py) and the KV page logs
# experiments/Qwen3-0.6B_<MMDDYY>/tables/mo_typ_*/kv_events.csv. Needs matplotlib and the Libertinus fonts.
# Charts: latency (TTFT, TPOT), memory, startup, memory_by_optimization. Diagrams: kv_pool (the pool to
# scale), kv_schedule (when each request runs), kv_timeline (pages held per step), weights (copies kept).
# Algorithms: pipeline (where our steps sit in MPK), block_search (the planner's choice of block size),
# replay (the pool is the peak of the pages promised), admission (when the scheduler starts a request).
import csv
import os
import sys

import figstyle as fs

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TABLES = os.path.join(ROOT, "experiments", "mem_opt_bench", "tables")
SYSTEMS = [("PyTorch eager", "PyTorch", 0), ("PyTorch CUDA graph", "CUDA graph", 1),
           ("MPK", "MPK", 3), ("MPK --mem-opt", "MPK, memory-optimized (ours)", 5)]


def table(name):
    def num(v):
        try:
            return float(v)
        except ValueError:
            return v or None
    return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(TABLES, name)))]


def fmt(v):
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


# Log axis with 1, 2, 5, 10, ... written out, as the linear axes are.
def plain_log(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(fs.matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(fs.matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(fs.matplotlib.ticker.NullLocator())


# One group of bars per model, one bar per system, the value above each bar.
def grouped(ax, rows, key, ylabel, legend=False, log=False):
    models = [m for m in dict.fromkeys(r["model"] for r in rows)]
    width, top = 0.2, 0
    for j, (system, short, style) in enumerate(SYSTEMS):
        xs, hs = [], []
        for i, m in enumerate(models):
            r = next((r for r in rows if r["model"] == m and r["system"] == system and r["batch"] == 1), None)
            if r and r.get(key) is not None:
                xs.append(i + (j - 1.5) * width)
                hs.append(r[key])
        fs.bar(ax, xs, hs, style, width=width * 0.88, label=short)
        for x, h in zip(xs, hs):
            ax.annotate(fmt(h), (x, h), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", fontsize=6.3)
        top = max([top] + hs)
    ax.set_xticks(range(len(models)), [m.replace("Qwen3-", "Qwen3 ") for m in models])
    ax.set_ylabel(ylabel)
    if log:
        plain_log(ax)
        ax.set_ylim(top=top * 1.6)
    else:
        ax.set_ylim(0, top * 1.12)
    ax.set_xlim(-0.5, len(models) - 0.5)
    if legend:
        ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handletextpad=0.4)


def latency(rows, out):
    fig, axes = fs.plt.subplots(1, 2, figsize=(6.9, 2.0))
    grouped(axes[0], rows, "ttft_ms", "Time to first token (ms)", log=True)
    grouped(axes[1], rows, "tpot_ms", "Time per output token (ms)", log=True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.95), columnspacing=1.4, handletextpad=0.4)
    fig.subplots_adjust(wspace=0.24)
    fs.save(fig, out, "latency")


def single(rows, key, ylabel, out, name):
    fig, ax = fs.plt.subplots(figsize=(3.4, 2.0))
    grouped(ax, rows, key, ylabel)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.93), columnspacing=1.2, handletextpad=0.4)
    fs.save(fig, out, name)


# GPU memory of Qwen3-0.6B with one optimization at a time: the milestone chart of the defense.
def by_optimization(rows, out):
    names = {"none": "MPK", "pool": "KV pool", "weights": "weights", "head": "vocab table",
             "pool,weights,head": "all three"}
    fig, ax = fs.plt.subplots(figsize=(3.4, 1.9))
    for i, r in enumerate(rows):
        fs.bar(ax, [i], [r["gpu_gib"]], [0, 1, 2, 3, 5][i], width=0.68)
        ax.annotate(f"{r['gpu_gib']:.2f}", (i, r["gpu_gib"]), xytext=(0, 1.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(rows)), [names[r["mem_opt"]] for r in rows], fontsize=8.5)
    ax.set_ylabel("GPU memory (GiB)")
    ax.set_ylim(0, max(r["gpu_gib"] for r in rows) * 1.13)
    fs.save(fig, out, "memory_by_optimization")


# (admit step, finish step) per request and the pages held at every step, from MPK's KV page log
# (type 1 alloc, 2 free, 3 step, 4 move of a request from slot `request_slot` to slot `page`).
def schedule(path):
    slot, reqs, held, step, n = {}, [], [], 0, 0
    for e in csv.DictReader(open(path)):
        t, s, p = int(e["type"]), int(e["request_slot"]), int(e["page"])
        if t == 3:
            step += 1
            held.append(n)
        elif t == 1:
            if s not in slot:
                slot[s] = len(reqs)
                reqs.append([step, None, 0])
            reqs[slot[s]][2] += 1
            n += 1
        elif t == 2:
            r = reqs[slot[s]]
            r[2] -= 1
            n -= 1
            if r[2] == 0:
                r[1] = step
                del slot[s]
        elif t == 4:
            slot[p] = slot.pop(s)
    return [(a, b if b is not None else step) for a, b, _ in reqs], held


def kv_log(date, run):
    return os.path.join(ROOT, "experiments", f"Qwen3-0.6B_{date}", "tables", run, "kv_events.csv")


def mib(v):
    return f"{v:.0f} MiB"


# The pool of each configuration drawn to scale; dark: the pages held at the peak.
def kv_pool(burst, date, out):
    rows = [(r, cap) for r, cap in ((next((b for b in burst if b["run"] == run), None), cap) for run, cap in (
        ("mo_typ_base", "fixed pool (baseline)"), ("mo_typ_pool", "sized to the requests (ours)"),
        ("mo_typ_floor", "one sequence, requests wait (ours)"))) if r]
    full, scale = 252, 252 / max(r["kv_pool_mib"] for r, _ in rows)
    fig, ax = fs.canvas(300, 26 * len(rows) + 2)
    for i, (r, cap) in enumerate(rows):
        y, pages = 10 + 26 * i, int(r["kv_pages"])
        w = r["kv_pool_mib"] * scale
        peak = max(schedule(kv_log(date, r["run"]))[1])
        fs.caption(ax, 1, y - 3, cap)
        if w / pages >= 3:  # wide enough to draw every page
            for p in range(pages):
                fs.box(ax, p * w / pages, y, w / pages, 11, fill=fs.DARK if p < peak else fs.LIGHT)
        else:
            fs.box(ax, 0, y, w, 11, fill=fs.LIGHT)
            fs.box(ax, 0, y, w * peak / pages, 11, fill=fs.DARK)
        fs.label(ax, w + 5, y + 5.5, f"{pages} × {int(r['kv_block_tokens'])} · {mib(r['kv_pool_mib'])}")
    fs.save(fig, out, "kv_pool")


# One row per request, from the step it is admitted to the step it ends.
def kv_schedule(burst, date, out):
    runs = [(run, cap) for run, cap in (("mo_typ_base", "admit when a slot is free (baseline)"),
                                        ("mo_typ_floor", "admit when the pool can hold the request (ours)"))
            if os.path.exists(kv_log(date, run))]
    scheds = [schedule(kv_log(date, run))[0] for run, _ in runs]
    last = max(b for s in scheds for _, b in s)
    n = max(len(s) for s in scheds)
    x0, w, rh = 16, 280, 1.9
    panel = n * rh + 26
    fig, ax = fs.canvas(x0 + w + 4, panel * len(runs) + 2)
    ticks = [t for t in range(0, int(last) + 1, 1000 if last > 4000 else 500)]
    for k, ((run, cap), sched) in enumerate(zip(runs, scheds)):
        top = k * panel + 20
        fs.caption(ax, x0, top - 11, cap)
        for t in ticks:
            x = x0 + w * t / last
            ax.plot([x, x], [top - 2, top + n * rh + 2], color=fs.GRID, lw=0.45, ls=(0, (1, 2.2)))
            ax.text(x, top - 3.5, f"{t}", fontsize=4.7, color=fs.TICK, ha="center", va="baseline")
        for i, (a, b) in enumerate(sched):
            fs.box(ax, x0 + w * a / last, top + i * rh, w * (b - a) / last, rh, fill=fs.MID, lw=0.3)
        ax.text(x0 - 4, top + n * rh / 2, "requests", fontsize=7.8, rotation=90, ha="center", va="center")
        ax.text(x0 + w, top - 11, f"{max(b for _, b in sched)} steps", fontsize=8.3, ha="right", va="baseline")
    fs.save(fig, out, "kv_schedule")


# KV memory held at every scheduler step against the pool that was allocated.
def kv_timeline(burst, date, out):
    fig, ax = fs.plt.subplots(figsize=(3.4, 1.8))
    for run, name, style in (("mo_typ_base", "baseline", dict(color="black", lw=0.9)),
                             ("mo_typ_pool", "ours", dict(color="0.45", lw=0.9)),
                             ("mo_typ_floor", "ours, one sequence", dict(color="black", lw=0.7, ls=(0, (4, 2))))):
        r = next((b for b in burst if b["run"] == run), None)
        if not r or not os.path.exists(kv_log(date, run)):
            continue
        page = r["kv_pool_mib"] / r["kv_pages"]
        held = [h * page for h in schedule(kv_log(date, run))[1]]
        ax.step(range(len(held)), held, where="post", label=name, **style)
    plain_log(ax)
    ax.set_xlabel("Scheduler step")
    ax.set_ylabel("KV memory held (MiB)")
    ax.set_xlim(0)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), columnspacing=1.0, handletextpad=0.4)
    fs.save(fig, out, "kv_timeline")


# The weight copies on the GPU; dashed: freed.
def weights(out):
    fig, ax = fs.canvas(220, 101)
    w, h, g = 66, 14, 10

    def row(y, cap, names, freed):
        if cap:
            fs.caption(ax, 1, y - 4, cap)
        for i, n in enumerate(names):
            x = i * (w + g)
            gone = i in freed
            fs.box(ax, x, y, w, h, n, fill=fs.WHITE if gone else fs.MID if i < len(names) - 1 else fs.LIGHT,
                   linestyle=(0, (2, 2)) if gone else "-")
            if i:
                fs.arrow(ax, x - g, x, y + h / 2)

    row(11, "both copies kept (baseline)", ["q, k, v · gate, up", "shuffled copy", "kernel"], ())
    row(29, None, ["vocab table", "padded copy", "kernel"], ())
    row(66, "one copy kept (ours)", ["q, k, v · gate, up", "shuffled copy", "kernel"], (0,))
    row(84, None, ["vocab table", "padded copy", "kernel"], (0,))
    fs.save(fig, out, "weights")


# MPK's steps from model to run; grey: ours.
def pipeline(out):
    steps = [("KV plan", 1), ("model", 0), ("task graph", 0), ("CUDA", 0), ("kernel", 0), ("free weights", 1),
             ("scheduler", 1)]
    w, h, g = 44, 14, 8
    fig, ax = fs.canvas(len(steps) * (w + g) - g + 1, h + 1)
    for i, (name, ours) in enumerate(steps):
        x = i * (w + g)
        fs.box(ax, x, 0.5, w, h, name, fill=fs.MID if ours else fs.LIGHT, size=7.6)
        if i:
            fs.arrow(ax, x - g, x, 0.5 + h / 2)
    fs.save(fig, out, "pipeline")


# One row per block size the planner tried: the pool it needs, to scale; dark: the smallest, which it takes.
def block_search(out):
    rows = table("block_search.csv")
    x0, scale, rh = 24, 196 / max(r["pool_mib"] for r in rows), 13
    fig, ax = fs.canvas(300, rh * len(rows) + 10)
    fs.caption(ax, 0, 6, "block", size=7.5)
    for i, r in enumerate(rows):
        y, w, pages = 10 + rh * i, r["pool_mib"] * scale, int(r["pages"])
        fill = fs.DARK if r["chosen"] == "True" else fs.LIGHT
        fs.label(ax, x0 - 5, y + 4.5, f"{int(r['block_tokens'])}", ha="right")
        if w / pages >= 3:
            for p in range(pages):
                fs.box(ax, x0 + p * w / pages, y, w / pages, 9, fill=fill)
        else:
            fs.box(ax, x0, y, w, 9, fill=fill)
        fs.label(ax, x0 + w + 5, y + 4.5, f"{pages} pages · {mib(r['pool_mib'])}")
    fs.save(fig, out, "block_search")


def requests(path, max_seq_length=4096):
    rows = [(int(r["qwen_prompt_tokens"]), int(r["qwen_response_tokens"])) for r in csv.DictReader(open(path))]
    return [(p, r) for p, r in rows if p >= 1 and r >= 1 and p + r <= max_seq_length]


# Pages promised to the running requests (each to its end) and pages held, per step; the pool is the peak.
def replay(burst, date, out):
    r = next(b for b in burst if b["run"] == "mo_typ_pool")
    block = int(r["kv_block_tokens"])
    sched, held = schedule(kv_log(date, "mo_typ_pool"))
    need = [-(-(p + q) // block) for p, q in requests(os.path.join(ROOT, "data", "burstgpt", "qwen", "window_typical_10min.csv"))]
    promised = [0] * len(held)
    for (a, b), n in zip(sched, need):
        for s in range(a, min(b, len(held))):
            promised[s] += n
    fig, ax = fs.plt.subplots(figsize=(3.4, 1.7))
    ax.step(range(len(held)), promised, where="post", color="black", lw=0.9, label="promised")
    ax.step(range(len(held)), held, where="post", color="0.5", lw=0.9, label="held")
    ax.axhline(r["kv_pages"], color="black", lw=0.6, ls=(0, (4, 2)))
    ax.text(len(held), r["kv_pages"] + 1, f"pool: {int(r['kv_pages'])} pages", ha="right", va="bottom", fontsize=8)
    ax.set_xlabel("Scheduler step")
    ax.set_ylabel("KV pages")
    ax.set_xlim(0, len(held))
    ax.set_ylim(0, r["kv_pages"] * 1.22)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), columnspacing=1.0, handletextpad=0.4)
    fs.save(fig, out, "replay")


# When the scheduler starts the next request, and the pool it checks: promised, the request, free.
def admission(out):
    fig, ax = fs.canvas(232, 100)
    w, h, g = 50, 14, 10

    def row(y, cap, names, ours):
        fs.caption(ax, 1, y - 4, cap)
        for i, n in enumerate(names):
            x = i * (w + g)
            fs.box(ax, x, y, w, h, n, fill=fs.MID if i in ours else fs.LIGHT)
            if i:
                fs.arrow(ax, x - g, x, y + h / 2)

    row(11, "slot free (baseline)", ["queue", "free slot", "batch"], ())
    row(45, "pool holds it to the end (ours)", ["queue", "free slot", "pages fit", "batch"], (2,))
    y, x = 70, 2 * (w + g)
    ax.plot([x + w / 2, x + w / 2], [45 + h, y], color="black", lw=0.5)
    for x0, ww, fill, hatch in ((0, 118, fs.DARK, None), (118, 44, fs.MID, "////"), (162, 68, fs.LIGHT, None)):
        fs.box(ax, x0, y, ww, 10, fill=fill, hatch=hatch)
    for xc, t in ((59, "promised"), (140, "request"), (196, "free")):
        ax.text(xc, y + 19, t, fontsize=7.5, ha="center", va="baseline", color=fs.NOTE)
    fs.save(fig, out, "admission")


def main():
    date = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "figures")
    fs.setup()
    rows, burst = table("summary.csv"), table("burstgpt.csv")
    latency(rows, out)
    single(rows, "gpu_gib", "GPU memory (GiB)", out, "memory")
    single(rows, "startup_s", "Time to ready (s)", out, "startup")
    by_optimization(table("by_optimization.csv"), out)
    kv_pool(burst, date, out)
    kv_schedule(burst, date, out)
    kv_timeline(burst, date, out)
    weights(out)
    pipeline(out)
    block_search(out)
    replay(burst, date, out)
    admission(out)
    print("wrote", ", ".join(sorted(f for f in os.listdir(out) if f.endswith(".pdf"))), "to", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
