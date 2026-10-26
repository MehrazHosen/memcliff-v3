"""Turn runs.jsonl into a summary table and figures.

Usage (from the repo root):
    python3 -m memcliff.analyze results/v1-course/<hostname>

Writes, inside that folder:
    summary.csv                 one row per (mode, cap): medians, spread, failures
    figures/tg_speed.png        generation speed vs memory cap
    figures/tg_reread.png       evicted pages brought back per generated token vs memory cap
    figures/pp_speed.png        prompt speed vs memory cap

Needs matplotlib (pip install matplotlib). The summary table works without it.
"""

import csv
import json
import os
import statistics
import sys

GiB = 1024.0 ** 3

# Categorical slots 1-3 of the reference palette (validated for all pairs).
MODE_COLORS = {"mmap-noswap": "#2a78d6", "anon-swap": "#eb6834", "anon-noswap": "#1baf7a"}
MODE_LABELS = {"mmap-noswap": "mmap, no swap (default)",
               "anon-swap": "anonymous weights + swap",
               "anon-noswap": "anonymous weights, no swap"}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load_runs(folder):
    runs = []
    with open(os.path.join(folder, "runs.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs


def quartiles(values):
    v = sorted(values)
    if not v:
        return None, None, None
    if len(v) == 1:
        return v[0], v[0], v[0]
    q = statistics.quantiles(v, n=4, method="inclusive")
    return q[0], statistics.median(v), q[2]


def summarize(runs):
    groups = {}
    for r in runs:
        groups.setdefault((r["mode"], r["cap_label"]), []).append(r)
    rows = []
    for (mode, label), rs in groups.items():
        ok = [r for r in rs if r["status"] == "ok"]
        model_bytes = rs[0]["model_bytes"]

        def col(key, scale=1.0):
            return [r[key] * scale for r in ok if r.get(key) is not None]

        tg_q1, tg_med, tg_q3 = quartiles(col("tg_tps"))
        pp_q1, pp_med, pp_q3 = quartiles(col("pp_tps"))
        b_q1, b_med, b_q3 = quartiles(col("tg_reread_bytes_per_token", 1.0 / model_bytes))
        _, disk_med, _ = quartiles(col("tg_bytes_per_token", 1.0 / model_bytes))
        _, write_med, _ = quartiles([r["phases"]["tg"]["wbytes"] / float(r["phases"]["tg"]["tokens"]) / model_bytes
                                     for r in ok if r.get("phases", {}).get("tg", {}).get("tokens")])
        _, mf_med, _ = quartiles(col("tg_majfault_per_token"))
        _, rf_med, _ = quartiles(col("tg_refault_file_per_token"))
        _, psi_med, _ = quartiles(col("tg_psi_some_frac"))
        _, peak_med, _ = quartiles(col("mem_peak", 1.0 / GiB))
        rows.append({
            "mode": mode, "cap_label": label,
            "cap_frac": rs[0]["cap_frac"],
            "cap_gib": None if rs[0]["cap_bytes"] is None else rs[0]["cap_bytes"] / GiB,
            "model_gib": model_bytes / GiB,
            "n_runs": len(rs), "n_ok": len(ok),
            "n_oom": sum(r["status"] == "oom" for r in rs),
            "n_timeout": sum(r["status"] == "timeout" for r in rs),
            "n_error": sum(r["status"] == "error" for r in rs),
            "tg_tps_median": tg_med, "tg_tps_q1": tg_q1, "tg_tps_q3": tg_q3,
            "pp_tps_median": pp_med, "pp_tps_q1": pp_q1, "pp_tps_q3": pp_q3,
            "tg_reread_per_token_x_model_median": b_med,
            "tg_reread_per_token_x_model_q1": b_q1, "tg_reread_per_token_x_model_q3": b_q3,
            "tg_disk_read_per_token_x_model_median": disk_med,
            "tg_disk_write_per_token_x_model_median": write_med,
            "tg_majfaults_per_token_median": mf_med,
            "tg_file_refaults_per_token_median": rf_med,
            "tg_psi_some_frac_median": psi_med,
            "mem_peak_gib_median": peak_med,
        })
    order = {"mmap-noswap": 0, "anon-swap": 1, "anon-noswap": 2}
    rows.sort(key=lambda r: (order.get(r["mode"], 9), -(r["cap_frac"] if r["cap_frac"] is not None else 1e9)))
    return rows


def write_summary(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------- figures

def _style(ax, plt):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plain_number(y, _pos=None):
    """Tick labels like 0.5, 2, 20 instead of 2x10^1."""
    if y >= 1:
        return "%g" % round(y, 1)
    return "%g" % float("%.2g" % y)


def _line_plot(rows, key_med, key_q1, key_q3, ylabel, title, path, logy=False, reference=None, extra=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _style(ax, plt)

    modes = [m for m in MODE_COLORS if any(r["mode"] == m for r in rows)]
    capped = [r for r in rows if r["cap_frac"] is not None]
    failed_label_done = set()

    for mode in modes:
        color = MODE_COLORS[mode]
        pts = sorted((r for r in capped if r["mode"] == mode and r[key_med] is not None),
                     key=lambda r: r["cap_frac"])
        if pts:
            xs = [p["cap_frac"] * 100 for p in pts]
            ys = [p[key_med] for p in pts]
            lo = [p[key_med] - p[key_q1] for p in pts]
            hi = [p[key_q3] - p[key_med] for p in pts]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=color, linewidth=2, marker="o", markersize=5,
                        capsize=0, elinewidth=1.2, label=MODE_LABELS.get(mode, mode))
        # Caps where every run failed: an x on the bottom edge, in the mode's color.
        for r in capped:
            if r["mode"] == mode and r["n_ok"] == 0:
                what = "OOM" if r["n_oom"] else ("timeout" if r["n_timeout"] else "error")
                x = r["cap_frac"] * 100
                ax.plot([x], [0.03], marker="x", color=color, markersize=8, mew=2, linestyle="none",
                        transform=ax.get_xaxis_transform(), clip_on=False)
                if x not in failed_label_done:
                    ax.annotate(what, (x, 0.03), xycoords=ax.get_xaxis_transform(), xytext=(0, 7),
                                textcoords="offset points", ha="center", fontsize=7.5, color=INK_2)
                    failed_label_done.add(x)

    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(_plain_number))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, p: ""))

    if extra:
        xs, ys, text = extra
        ax.plot(xs, ys, color=INK_2, linewidth=1.2, linestyle=(0, (2, 2)), label=text)

    for y, text in (reference or []):
        ax.axhline(y, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(text, (0.01, y), xycoords=ax.get_yaxis_transform(), xytext=(0, 4),
                    textcoords="offset points", fontsize=8, color=INK_2)

    base = [r for r in rows if r["cap_frac"] is None and r["mode"] == "mmap-noswap" and r[key_med]]
    if base:
        ax.axhline(base[0][key_med], color=INK_2, linewidth=1, linestyle=":")
        ax.annotate("no memory cap (mmap)", (0.01, base[0][key_med]), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK_2)

    ax.axvline(100, color=GRID, linewidth=1)
    ax.set_xlabel("Memory cap (% of model file size)", color=INK, fontsize=10)
    ax.set_ylabel(ylabel, color=INK, fontsize=10)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left", fontweight="bold")
    # Legend in its own row under the title, so it never covers data.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.95),
               ncol=2 if len(labels) > 3 else 3, frameon=False, fontsize=8.5)
    fig.text(0.01, 0.01, "Dots: median of 5 runs. Bars: middle 50% of runs. x: every run failed at that cap.\n"
             "Where lines overlap, the modes gave the same result.",
             fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.88))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def make_figures(rows, folder):
    fig_dir = os.path.join(folder, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    _line_plot(rows, "tg_tps_median", "tg_tps_q1", "tg_tps_q3", "Generation speed (tokens/s, log scale)",
               "Generation speed falls as the memory cap shrinks",
               os.path.join(fig_dir, "tg_speed.png"), logy=True)
    extra = None
    base = [r for r in rows if r["mode"] == "mmap-noswap" and r["cap_frac"] is None and r["mem_peak_gib_median"]]
    model_gib = next((r["model_gib"] for r in rows if r.get("model_gib")), None)
    if base and model_gib:
        # Memory the run needs besides the weights (buffers, KV cache), measured with no cap.
        overhead = max(0.0, base[0]["mem_peak_gib_median"] - model_gib) / model_gib
        xs = [x / 100.0 for x in range(30, 116)]
        ys = [min(1.0, max(0.0, 1.0 - (x - overhead))) for x in xs]
        extra = ([x * 100 for x in xs], ys, "best possible cache (keeps a fixed part of the model)")
    _line_plot(rows, "tg_reread_per_token_x_model_median", "tg_reread_per_token_x_model_q1",
               "tg_reread_per_token_x_model_q3", "Re-read per generated token (x model size)",
               "How much evicted memory must come back for each new token",
               os.path.join(fig_dir, "tg_reread.png"),
               reference=[(1.0, "whole model re-read every token")], extra=extra)
    _line_plot(rows, "pp_tps_median", "pp_tps_q1", "pp_tps_q3", "Prompt speed (tokens/s, log scale)",
               "Prompt processing speed vs memory cap",
               os.path.join(fig_dir, "pp_speed.png"), logy=True)
    return fig_dir


def main(argv):
    if len(argv) != 1:
        print(__doc__)
        return 2
    folder = argv[0]
    runs = load_runs(folder)
    rows = summarize(runs)
    path = os.path.join(folder, "summary.csv")
    write_summary(rows, path)
    print("Wrote %s (%d rows from %d runs)" % (path, len(rows), len(runs)))
    for r in rows:
        tg = r["tg_tps_median"]
        rd = r["tg_reread_per_token_x_model_median"]
        print("  %-12s %-9s ok %d/%d  tg %s  read/token %s" % (
            r["mode"], r["cap_label"], r["n_ok"], r["n_runs"],
            "%.2f tok/s" % tg if tg is not None else "-",
            "%.2fx model" % rd if rd is not None else "-"))
    try:
        fig_dir = make_figures(rows, folder)
        print("Figures in %s" % fig_dir)
    except ImportError:
        print("matplotlib is not installed, so no figures. Install it with: pip install matplotlib")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
