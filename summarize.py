"""Summarize all runs. Validation only unless --with_test.

python summarize.py [--runs runs] [--slurm_logs slurm_logs] [--out results] [--fig_dir figures] [--with_test]

Reads runs/*/config.json and log.csv, the Slurm logs (skipped batches, job ids) and, if present,
slurm_logs/sacct.txt (job elapsed times, written when results are copied back). Writes
results/validation_summary.md, diagnostic PDF figures in results/figures/, the report and README figures in
figures/ (val_curves.pdf, training_curve.pdf/.png, val_curves.png) and LaTeX tables in results/tables/; prints the
summary.

A run has "escaped" the CTC plateau if its best validation CER is under 40%. Reporting rule (Dec 6): per
configuration and split, escaped k of N and mean +- std over the escaped runs; if no run of a configuration
escaped (the MLP), mean +- std over all its runs, marked with a dagger.

Roles (Dec 6): the final model is the per-session GRU with half noise + warm-up 50-100. Main table (test):
final model, full noise + warm-up, shared input layer and MLP (both half + warm-up), reference row. Tuning
table (validation): no noise, constant half, constant full, half + warm-up, full + warm-up. Shared-input and MLP
runs with constant half noise are superseded (per-run list only). 40/80 ms and lr 3e-4: validation only.

--with_test adds the test tables (results/test_summary.md). It reads the test results of the main-table runs
only, and only once all of them have finished; use it once, after every choice has been made on validation.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

ESCAPE = 0.40
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # dataviz reference palette, fixed order
GRAY = "#666666"
# Reference rows (neither is our model; neither uses a language model). Values in %: (CER, CER CI, WER, WER CI).
REFERENCES = [
    {"label": "Original decoder, offline, raw output", "cite": "willett2021code", "mark": "a",
     # "Raw" rows of the results table in the reference repository's README (checked against our copy,
     # data/ref_code/handwritingBCI-main/README.md, Dec 6)
     "HeldOutTrials": (2.78, (2.20, 3.41), 12.88, (10.28, 15.63)),
     "HeldOutBlocks": (5.32, (4.81, 5.86), 23.28, (21.27, 25.41)),
     "note": "Not our model; no language model. Trained with HMM-inferred character labels at every time step "
             "and with synthetic sentences."},
    {"label": "Original real-time decoder", "cite": "willett2021data", "mark": "b",
     # rnn_decodedText stored with the dataset, on the 228 HeldOutBlocks test sentences, scored with metrics.py
     "HeldOutBlocks": (7.64, (6.89, 8.39), 31.07, (28.41, 33.76)),
     "note": "Not our model; no language model. The output stored with the dataset, scored by us; HeldOutBlocks "
             "only, where every test sentence was written with this decoder running."},
]
FINAL = "half + warm-up"            # group of the final model (per-session GRU, 20 ms)
# main table (test, after "open test"): (row label, group)
MAIN_TABLE = [("Final model (half noise + warm-up)", FINAL), ("Full noise + warm-up", "full + warm-up"),
              ("Shared input layer (half + warm-up)", "shared, half + warm-up"),
              ("MLP (half + warm-up)", "MLP, half + warm-up"), ("No augmentation", "no noise")]
# tuning table (validation): (noise label, group), per-session GRU at 20 ms
TUNING = [("none", "no noise"), ("constant half (0.6 / 0.3)", "constant half"),
          ("constant full (1.2 / 0.6)", "constant full"), ("half, warm-up 50--100", FINAL),
          ("full, warm-up 50--100", "full + warm-up")]
# groups reported on validation only (diagnostics); never in the test tables
VAL_ONLY = ("40 ms", "80 ms", "lr 3e-4")
EXPECTED_MAIN_RUNS = 30            # 5 main-table configurations x 2 splits x 3 seeds
DAGGER_NOTE = "† no run escaped: mean ± std over all runs"


# ---------------------------------------------------------------- reading runs
def classify(name, a):
    """Report group of a run, and whether it is listed at all (False: smoke, pilot, cancelled)."""
    if name.startswith("smoke"):
        return "smoke / debug", False
    if a["patience"] < a["max_epochs"]:
        return "pilot (patience 30)", False
    if a["max_epochs"] < 600:
        return "smoke / debug", False
    if a.get("single_letters"):
        return "cancelled: single letters (parked)", False
    if name.endswith("-c600") and a["input_layer"] == "shared":
        return "cancelled: shared input, first grid", False
    if name.endswith("-c600") and a["encoder"] == "mlp":
        return "superseded: MLP with full noise, first grid", False
    if a["no_aug"]:
        noise = "no noise"
    elif a.get("noise_warmup"):
        noise = ("half" if a["offset_sd"] == 0.3 else "full") + " + warm-up"
    else:
        noise = "constant half" if a["offset_sd"] == 0.3 else "constant full"
    if a["encoder"] == "mlp" or a["input_layer"] == "shared":
        model = "MLP" if a["encoder"] == "mlp" else "shared"
        if a["bin_ms"] != 20 or noise not in ("constant half", FINAL):
            return f"other: {model}, {noise}", False
        return f"{model}, {noise}" + (" (superseded)" if noise == "constant half" else ""), True
    if a["bin_ms"] != 20:
        return f"{a['bin_ms']} ms, {noise}", True
    if a["lr"] != 1e-3:
        return ("lr 3e-4" if a["lr"] == 3e-4 else f"lr {a['lr']:g}"), True
    return noise, True


def role(r):
    """Where a run appears in the report."""
    if not r["report"]:
        return "excluded"
    g, roles = r["group"], []
    if g in [m for _, m in MAIN_TABLE]:
        roles.append("main table")
    if g in [t for _, t in TUNING]:
        roles.append("tuning")
    if g.startswith(VAL_ONLY):
        roles.append("val only")
    if g.endswith("(superseded)"):
        roles.append("superseded")
    return " + ".join(roles) or "other"


def slurm_attempts(log_dir):
    """run name -> list of (job id, log text), in submission order. If an attempt started from scratch
    (no "Resumed from"), earlier attempts belonged to a discarded run directory and are dropped."""
    by_run = {}
    for f in glob.glob(os.path.join(log_dir, "hw-*.out")):
        text = open(f, errors="replace").read()
        m = re.search(r"--run_name (\S+)", text)
        if not m:
            continue
        job = re.search(r"hw-[a-z]+-(\d+(?:_\d+)?)\.out$", f).group(1)
        by_run.setdefault(m.group(1), []).append((job, text))
    for run, attempts in by_run.items():
        attempts.sort(key=lambda jt: [int(p) for p in jt[0].split("_")])
        fresh = [i for i, (_, t) in enumerate(attempts) if "Resumed from" not in t]
        by_run[run] = attempts[fresh[-1]:] if fresh else attempts
    return by_run


def read_sacct(log_dir):
    """job id -> elapsed seconds, from slurm_logs/sacct.txt (sacct -X -P -o JobID,JobName,State,ElapsedRaw,...)."""
    path = os.path.join(log_dir, "sacct.txt")
    if not os.path.exists(path):
        return {}
    out = {}
    for line in open(path):
        p = line.strip().split("|")
        if len(p) >= 4 and p[3].isdigit():
            out[p[0]] = int(p[3])
    return out


def load_runs(runs_dir, log_dir):
    attempts, sacct = slurm_attempts(log_dir), read_sacct(log_dir)
    runs = []
    for cfg_path in sorted(glob.glob(os.path.join(runs_dir, "*", "config.json"))):
        d = os.path.dirname(cfg_path)
        name = os.path.basename(d)
        a = json.load(open(cfg_path))["args"]
        log = list(csv.DictReader(open(os.path.join(d, "log.csv")))) if os.path.exists(os.path.join(d, "log.csv")) else []
        group, report = classify(name, a)
        r = {"name": name, "dir": d, "args": a, "group": group, "report": report,
             "split": a["split"], "seed": a["seed"], "max_epochs": a["max_epochs"],
             "epochs": [int(x["epoch"]) for x in log], "val_cer": [float(x["val_cer"]) for x in log],
             "train_loss": [float(x["train_loss"]) for x in log], "val_loss": [float(x["val_loss"]) for x in log],
             "seconds": sum(float(x["seconds"]) for x in log)}
        r["done"] = len(r["epochs"]) and r["epochs"][-1] >= r["max_epochs"]
        if r["val_cer"]:
            i = int(np.argmin(r["val_cer"]))
            r["best"], r["best_epoch"] = r["val_cer"][i], r["epochs"][i]
            r["escape_epoch"] = next((e for e, c in zip(r["epochs"], r["val_cer"]) if c < ESCAPE), None)
        else:
            r["best"], r["best_epoch"], r["escape_epoch"] = float("nan"), None, None
        r["escaped"] = r["best"] < ESCAPE
        texts = attempts.get(name, [])
        r["skipped"] = sum(int(x) for _, t in texts for x in re.findall(r"\((\d+) batches skipped", t))
        jobs = [j for j, _ in texts]
        if jobs and all(j in sacct for j in jobs):
            r["gpu_min"], r["gpu_src"] = sum(sacct[j] for j in jobs) / 60, "sacct"
        else:
            r["gpu_min"], r["gpu_src"] = r["seconds"] / 60, "epochs"
        r["jobs"] = jobs
        runs.append(r)
    return runs


# ---------------------------------------------------------------- tables
def pct(x):
    return f"{100 * x:.2f}" if x == x else "–"


def mean_std(values):
    if not values:
        return "–"
    if len(values) == 1:
        return f"{100 * values[0]:.2f} (n = 1)"
    return f"{100 * np.mean(values):.2f} ± {100 * np.std(values, ddof=1):.2f}"


def reported(sel, value=lambda r: r["best"]):
    """Values that go into mean +- std (reporting rule): the escaped runs; if none escaped, all runs.
    Returns (values, over_all_runs)."""
    esc = [value(r) for r in sel if r["escaped"]]
    return (esc, False) if esc else ([value(r) for r in sel], True)


def md_reported(sel, value=lambda r: r["best"]):
    vals, all_runs = reported(sel, value)
    return mean_std(vals) + (" †" if all_runs and vals else "")


GROUP_ORDER = [FINAL, "full + warm-up", "shared, half + warm-up", "MLP, half + warm-up", "no noise",
               "constant half", "constant full", "shared, constant half (superseded)",
               "MLP, constant half (superseded)", "40 ms, constant half", "40 ms, constant full",
               "80 ms, constant half", "80 ms, constant full", "lr 3e-4"]


def group_key(g):
    return (GROUP_ORDER.index(g) if g in GROUP_ORDER else len(GROUP_ORDER), g)


def gpu_hours_total(log_dir):
    """All hw- jobs in slurm_logs/sacct.txt (one GPU each), including smoke tests, debug jobs and running jobs
    (elapsed so far). Returns (hours, number of jobs, number still running)."""
    path = os.path.join(log_dir, "sacct.txt")
    if not os.path.exists(path):
        return None
    rows = [line.strip().split("|") for line in open(path)]
    rows = [p for p in rows if len(p) >= 4 and p[1].startswith("hw-") and p[3].isdigit()]
    return sum(int(p[3]) for p in rows) / 3600, len(rows), sum(p[2] in ("RUNNING", "PENDING") for p in rows)


def validation_tables(runs, log_dir="slurm_logs"):
    rep = [r for r in runs if r["report"]]
    lines = ["# Validation summary", "",
             f"Escaped = best validation CER under {100 * ESCAPE:.0f}%. Mean ± std (sample std) over escaped runs; "
             f"{DAGGER_NOTE}.",
             "Role: main table = in the test table later; tuning = in the validation tuning table; val only = "
             "diagnostics; superseded = per-run list only.", "",
             "## Per configuration and split", "",
             "| Configuration | Role | Split | Escaped | Best val CER %, mean ± std | Seeds (best val CER %) | Unfinished |",
             "|---|---|---|---|---|---|---|"]
    for g in sorted({r["group"] for r in rep}, key=group_key):
        for split in ["HeldOutTrials", "HeldOutBlocks"]:
            sel = sorted([r for r in rep if r["group"] == g and r["split"] == split], key=lambda r: r["seed"])
            if not sel:
                continue
            n_esc = sum(r["escaped"] for r in sel)
            seeds = ", ".join(f"s{r['seed']} {pct(r['best'])}{'' if r['escaped'] else ' STUCK'}"
                              f"{'' if r['done'] else ' (running)'}" for r in sel)
            unfinished = sum(not r["done"] for r in sel)
            lines.append(f"| {g} | {role(sel[0])} | {split} | {n_esc} of {len(sel)} | {md_reported(sel)} | {seeds} | "
                         f"{unfinished or ''} |")
    lines += ["", "## Every run", "",
              "| Run | Configuration | Role | Split | Seed | Epochs | Best val CER % (epoch) | Escape epoch | Escaped "
              "| Skipped batches | GPU min |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (not r["report"], group_key(r["group"]), r["split"], r["seed"], r["name"])):
        ep = f"{r['epochs'][-1] if r['epochs'] else 0}/{r['max_epochs']}"
        gpu = f"{r['gpu_min']:.0f}" + ("" if r["gpu_src"] == "sacct" else "*")
        lines.append(f"| {r['name']} | {r['group']} | {role(r)} | {r['split']} | {r['seed']} | {ep} | "
                     f"{pct(r['best'])} ({r['best_epoch']}) | {r['escape_epoch'] or '–'} | "
                     f"{'yes' if r['escaped'] else '**STUCK**'} | {r['skipped']} | {gpu} |")
    lines += ["", "GPU min: from sacct (all attempts of the run); * = sum of epoch times only (no sacct record).",
              "Not listed: the 2 NaN runs moved to runs_failed/ (restarted from scratch under the same names)."]
    total = gpu_hours_total(log_dir)
    if total:
        lines.append(f"GPU-hours, all hw- jobs in sacct.txt (incl. smoke, debug, failed): {total[0]:.1f} h over "
                     f"{total[1]} jobs ({total[2]} still running or pending, counted so far).")
    return "\n".join(lines)


# ---------------------------------------------------------------- figures
def figures(runs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRAY, "axes.labelcolor": "#191919",
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    os.makedirs(out_dir, exist_ok=True)
    rep = [r for r in runs if r["report"]]

    def find(group, split, seed):
        return next((r for r in rep if r["group"] == group and r["split"] == split and r["seed"] == seed), None)

    def axes_style(ax, title):
        ax.set_yscale("log")
        ax.set_yticks([2, 5, 10, 20, 50, 100])
        ax.set_yticklabels(["2", "5", "10", "20", "50", "100"])
        ax.set_ylim(1.5, 130)
        ax.axhline(100 * ESCAPE, color=GRAY, lw=0.8, ls=":", zorder=0)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
        ax.set_xlabel("epoch")
        ax.set_title(title, fontsize=9, loc="left")

    def plot(ax, r, color, label):
        ax.plot(r["epochs"], [100 * c for c in r["val_cer"]], color=color, lw=1.4, label=label)

    made = []
    # 1. no / constant half / constant full noise, seed 0
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, split in zip(axs, ["HeldOutTrials", "HeldOutBlocks"]):
        for color, g in zip(COLORS, ["no noise", "constant half", "constant full"]):
            r = find(g, split, 0)
            if r:
                plot(ax, r, color, g)
        axes_style(ax, split)
    axs[0].set_ylabel("validation CER (%), log scale")
    axs[1].legend(loc="center right", bbox_to_anchor=(1, 0.6))
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "val_cer_augmentation.pdf")); plt.close(fig)
    made.append("val_cer_augmentation.pdf")

    # 2. all seeds of the final model (half + warm-up) and of constant half noise
    fig, axs = plt.subplots(2, 2, figsize=(7, 5), sharey=True, squeeze=False)
    for row, g in zip(axs, [FINAL, "constant half"]):
        for ax, split in zip(row, ["HeldOutTrials", "HeldOutBlocks"]):
            for r in sorted([r for r in rep if r["group"] == g and r["split"] == split], key=lambda r: r["seed"]):
                plot(ax, r, COLORS[r["seed"] % len(COLORS)], f"seed {r['seed']}")
            axes_style(ax, f"{split}, {g}")
            if any(not l.get_label().startswith("_") for l in ax.lines):
                ax.legend(loc="center right", bbox_to_anchor=(1, 0.6))
        row[0].set_ylabel("validation CER (%)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "val_cer_main_seeds.pdf")); plt.close(fig)
    made.append("val_cer_main_seeds.pdf")

    # 3. each warm-up run (per-session GRU) against the same seed with constant noise
    pairs = []
    for w in sorted([r for r in rep if r["group"] in (FINAL, "full + warm-up")],
                    key=lambda r: (r["group"], r["split"], r["seed"])):
        orig_group = "constant half" if w["group"] == FINAL else "constant full"
        pairs.append((w, find(orig_group, w["split"], w["seed"])))
    if pairs:
        n = len(pairs); cols = 3; rows = (n + cols - 1) // cols
        fig, axs = plt.subplots(rows, cols, figsize=(7.5, 2.4 * rows), sharey=True, squeeze=False)
        for ax, (w, o) in zip(axs.flat, pairs):
            hold, end = w["args"]["noise_warmup"]
            ax.axvspan(0, end, color="#f2f2f2", zorder=0)
            if o:
                plot(ax, o, COLORS[0], "constant noise")
            plot(ax, w, COLORS[1], f"warm-up {hold}-{end}")
            noise = "half" if w["group"] == FINAL else "full"
            axes_style(ax, f"{w['split'].replace('HeldOut', '')}, seed {w['seed']}, {noise} noise")
        for ax in list(axs.flat)[n:]:
            ax.axis("off")
        axs.flat[0].legend(loc="center right", bbox_to_anchor=(1, 0.6))
        for ax in axs[:, 0]:
            ax.set_ylabel("val CER (%)")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "val_cer_warmup.pdf")); plt.close(fig)
        made.append("val_cer_warmup.pdf")
    return made


# ---------------------------------------------------------------- report and README figures
def best_main_run(runs, split):
    """The final model of a split: the final-recipe run (half + warm-up) with the lowest best validation CER."""
    sel = [r for r in runs if r["report"] and r["group"] == FINAL and r["split"] == split]
    return min(sel, key=lambda r: r["best"]) if sel else None


def report_figures(runs, fig_dir):
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    rep = [r for r in runs if r["report"]]
    # 8 pt everywhere: the figures are included at their natural width, and figure text must be >= 8 pt
    style = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
             "legend.fontsize": 8, "axes.edgecolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
             "axes.labelcolor": "#191919", "axes.spines.top": False, "axes.spines.right": False,
             "legend.frameon": False, "pdf.fonttype": 42}
    made = []
    with plt.rc_context(style):
        # validation CER against epoch, seed 2, the five tuning settings (report figure: 5.5 x 1.6 in);
        # dotted lines at epochs 50 and 100 (warm-up: no noise until 50, full strength from 100)
        fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.6), sharey=True)
        for ax, split in zip(axs, ["HeldOutTrials", "HeldOutBlocks"]):
            for e in (50, 100):
                ax.axvline(e, color=GRAY, lw=0.5, ls=":", zorder=0)
            for color, (_, g) in zip(COLORS, TUNING):
                r = next((r for r in rep if r["group"] == g and r["split"] == split and r["seed"] == 2), None)
                if r:
                    ax.plot(r["epochs"], [100 * c for c in r["val_cer"]], color=color, lw=0.9, label=g)
            ax.set_yscale("log")
            ax.set_yticks([2, 5, 10, 20, 50, 100]); ax.set_yticklabels(["2", "5", "10", "20", "50", "100"])
            ax.set_ylim(1.5, 130); ax.set_xlim(0, 600)
            ax.set_xticks([0, 100, 200, 300, 400, 500, 600])
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
            ax.set_xlabel("epoch", labelpad=1)
            ax.set_title(split, loc="left", pad=2)          # panel label, not a figure title
        axs[0].set_ylabel("val. CER (%)")
        handles = {l.get_label(): l for ax in axs for l in ax.lines if not l.get_label().startswith("_")}
        order = [g for _, g in TUNING if g in handles]       # legend in the fixed TUNING order
        fig.legend([handles[g] for g in order], order, loc="upper center", ncol=len(order), handlelength=1.2,
                   handletextpad=0.4, columnspacing=1.0, bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0, 1, 0.85))
        for ext in ["pdf", "png"]:
            fig.savefig(os.path.join(fig_dir, f"val_curves.{ext}"), dpi=300)
        plt.close(fig)
        made += ["val_curves.pdf", "val_curves.png"]

        # training curve of the final model (best-validation main run per split): CTC loss and validation CER
        finals = [(split, best_main_run(runs, split)) for split in ["HeldOutTrials", "HeldOutBlocks"]]
        finals = [(s, r) for s, r in finals if r]
        if finals:
            fig, axs = plt.subplots(len(finals), 2, figsize=(5.5, 1.6 * len(finals)), squeeze=False)
            for row, (split, r) in zip(axs, finals):
                row[0].plot(r["epochs"], r["train_loss"], color=COLORS[0], lw=1.0, label="training (noise from epoch 50)" if r["args"].get("noise_warmup") else "training (with noise)")
                row[0].plot(r["epochs"], r["val_loss"], color=COLORS[1], lw=1.0, label="validation")
                row[0].set_yscale("log"); row[0].set_ylabel("CTC loss")
                row[0].set_title(f"{split}, seed {r['seed']}", loc="left", pad=2)
                row[0].legend(loc="upper right", handlelength=1.5)
                row[1].plot(r["epochs"], [100 * c for c in r["val_cer"]], color=COLORS[1], lw=1.0)
                row[1].set_yscale("log"); row[1].set_ylabel("val. CER (%)")
                row[1].set_yticks([2, 5, 10, 20, 50, 100]); row[1].set_yticklabels(["2", "5", "10", "20", "50", "100"])
                row[1].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                row[1].axvline(r["best_epoch"], color=GRAY, lw=0.6, ls=":")
                row[1].set_title(f"best {100 * r['best']:.2f}% at epoch {r['best_epoch']}", loc="left", pad=2)
                for ax in row:
                    ax.set_xlim(0, 600); ax.grid(axis="y", color="#e6e6e6", lw=0.5)
            for ax in axs[-1]:
                ax.set_xlabel("epoch", labelpad=1)
            fig.tight_layout(pad=0.3)
            for ext in ["pdf", "png"]:
                fig.savefig(os.path.join(fig_dir, f"training_curve.{ext}"), dpi=300)
            plt.close(fig)
            made += ["training_curve.pdf", "training_curve.png"]
    return made


# ---------------------------------------------------------------- LaTeX tables (booktabs)
def tex(text):
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        text = text.replace(a, b)
    return text


def tex_mean_std(values):
    if not values:
        return "--"
    if len(values) == 1:
        return f"{100 * values[0]:.2f}"
    return f"{100 * np.mean(values):.2f} $\\pm$ {100 * np.std(values, ddof=1):.2f}"


def latex_val_table(runs):
    """Tuning table: best validation CER of every 20 ms per-session GRU run in the five noise settings,
    with escaped k of N per setting and split."""
    lines = [r"\begin{tabular}{llcrrrl}", r"\toprule",
             r"Noise (white / offset SD) & Split & Escaped & Seed & Best val.\ CER (\%) & Epoch & Escape epoch \\",
             r"\midrule"]
    first = True
    for label, g in TUNING:
        sel = sorted([r for r in runs if r["report"] and r["group"] == g],
                     key=lambda r: (r["split"] != "HeldOutTrials", r["seed"]))
        if not sel:
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        for i, r in enumerate(sel):
            same = [s for s in sel if s["split"] == r["split"]]
            k_of_n = f"{sum(s['escaped'] for s in same)} of {len(same)}" if r is same[0] else ""
            esc = str(r["escape_epoch"]) if r["escaped"] else "stuck"
            lines.append(f"{label if i == 0 else ''} & {r['split'].replace('HeldOut', '') if r is same[0] else ''} & "
                         f"{k_of_n} & {r['seed']} & {100 * r['best']:.2f} & {r['best_epoch']} & {esc} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              f"% escaped = best validation CER below {100 * ESCAPE:.0f}%; escape epoch = first epoch below it"]
    return "\n".join(lines)


def main_rows(runs):
    """Main table cells: per MAIN_TABLE row and split, (values for CER, values for WER, over_all_runs, k, N)."""
    out = []
    for label, g in MAIN_TABLE:
        cells = {}
        for split in ["HeldOutTrials", "HeldOutBlocks"]:
            sel = [r for r in runs if r["report"] and r["group"] == g and r["split"] == split and "test" in r]
            cer, all_runs = reported(sel, lambda r: r["test"]["cer"])
            wer, _ = reported(sel, lambda r: r["test"]["wer"])
            cells[split] = (cer, wer, all_runs and bool(sel), sum(r["escaped"] for r in sel), len(sel))
        out.append((label, g, cells))
    return out


def mlp_note(runs):
    """Footnote for the MLP row, from the validation logs: where its best checkpoints are and what the noise
    strength was there (warm-up factor), and its validation CER at the last epoch."""
    sel = [r for r in runs if r["report"] and r["group"] == "MLP, half + warm-up"]
    if not sel:
        return None
    hold, end = sel[0]["args"]["noise_warmup"]
    factor = lambda e: min(1.0, max(0.0, (e - hold) / (end - hold)))
    eps = [r["best_epoch"] for r in sel]
    last = [r["val_cer"][-1] for r in sel]
    return (f"MLP: the best-validation checkpoints are at epochs {min(eps)}--{max(eps)}, during the warm-up (noise at "
            f"{100 * factor(min(eps)):.0f}--{100 * factor(max(eps)):.0f}% of its final strength); validation CER "
            f"rises again once the noise reaches full strength ({100 * min(last):.0f}--{100 * max(last):.0f}% at "
            f"epoch {sel[0]['epochs'][-1]}).")


def latex_main_table(runs):
    """Test CER / WER per model and split: mean +- std over escaped runs, or over all runs (dagger) if none
    escaped; escaped k/N; then the two reference rows with footnotes."""
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{HeldOutTrials} & \multicolumn{3}{c}{HeldOutBlocks} \\",
             r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
             r"Model & CER (\%) & WER (\%) & escaped & CER (\%) & WER (\%) & escaped \\", r"\midrule"]
    any_dagger = False
    for label, g, cells in main_rows(runs):
        row = []
        for split in ["HeldOutTrials", "HeldOutBlocks"]:
            cer, wer, dagger, k, n = cells[split]
            mark = r"$^\dagger$" if dagger else ""
            any_dagger |= dagger
            row += [tex_mean_std(cer) + mark, tex_mean_std(wer) + mark, f"{k}/{n}"]
        mark = r"$^\ddagger$" if g == "MLP, half + warm-up" and mlp_note(runs) else ""
        lines.append(f"{tex(label)}{mark} & " + " & ".join(row) + r" \\")
    lines.append(r"\midrule")
    for ref in REFERENCES:
        row = []
        for split in ["HeldOutTrials", "HeldOutBlocks"]:
            row += ([f"{ref[split][0]:.2f}", f"{ref[split][2]:.2f}", "--"] if split in ref else ["--", "--", "--"])
        lines.append(f"{ref['label']}~\\cite{{{ref['cite']}}}$^{ref['mark']}$ & " + " & ".join(row) + r" \\")
    lines.append(r"\bottomrule")
    notes = ([r"$^\dagger$ No run escaped the plateau: mean $\pm$ std over all runs."] if any_dagger else [])
    if mlp_note(runs):
        notes.append(r"$^\ddagger$ " + mlp_note(runs).replace("%", r"\%"))
    notes += [f"$^{ref['mark']}$ {tex(ref['note'])}" for ref in REFERENCES]
    lines += [r"\multicolumn{7}{p{0.95\linewidth}}{\footnotesize " + note + r"} \\" for note in notes]
    lines += [r"\end{tabular}",
              "% mean +- sample std over escaped runs (best validation CER < 40%), or over all runs if none escaped;",
              "% each run's best-validation checkpoint evaluated once on the test set. Reference 95% CIs (CER; WER):"]
    for ref in REFERENCES:
        for split in ["HeldOutTrials", "HeldOutBlocks"]:
            if split in ref:
                c, cci, w, wci = ref[split]
                lines.append(f"% {ref['label']}, {split}: CER {c:.2f} [{cci[0]:.2f}, {cci[1]:.2f}]; "
                             f"WER {w:.2f} [{wci[0]:.2f}, {wci[1]:.2f}]")
    return "\n".join(lines)


def test_rows(r):
    """Rows of test_decoded.csv with the sentence CER added."""
    rows = list(csv.DictReader(open(os.path.join(r["dir"], "test_decoded.csv"))))
    for row in rows:
        row["cer"] = int(row["char_errors"]) / max(int(row["n_chars"]), 1)
    return rows


def example_picks(rows):
    """The 5 lowest-CER, 5 median and 5 highest-CER sentences (stable sort: ties keep the file's order)."""
    rows = sorted(rows, key=lambda row: row["cer"])
    mid = len(rows) // 2
    return [("lowest CER", rows[:5]), ("median CER", rows[max(mid - 2, 0):mid + 3]), ("highest CER", rows[-5:])]


def latex_decoded(runs):
    """Three decoded test sentences (lowest, median, highest CER) from the final model of each split."""
    lines = [r"\begin{tabular}{llrp{0.62\linewidth}}", r"\toprule", r"Split & Example & CER (\%) & Sentence \\",
             r"\midrule"]
    for split in ["HeldOutTrials", "HeldOutBlocks"]:
        r = best_main_run(runs, split)
        if not r or not os.path.exists(os.path.join(r["dir"], "test_decoded.csv")):
            continue
        rows = sorted(test_rows(r), key=lambda row: row["cer"])
        picks = [("perfect" if rows[0]["cer"] == 0 else "best", rows[0]), ("median", rows[len(rows) // 2]),
                 ("worst", rows[-1])]
        split_label = f"{split.replace('HeldOut', '')} (seed {r['seed']})"
        for i, (kind, row) in enumerate(picks):
            lines.append(f"{split_label if i == 0 else ''} & {kind} & "
                         f"{100 * row['cer']:.1f} & true: {tex(row['true_text'])}\\newline decoded: "
                         f"{tex(row['decoded_text'])} \\\\")
        lines.append(r"\midrule" if split == "HeldOutTrials" else "")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(l for l in lines if l)


def escape_cell(r):
    """First epoch with validation CER below 40% (GRU runs only; the MLP never escapes)."""
    return str(r["escape_epoch"]) if r["args"]["encoder"] == "gru" and r["escape_epoch"] else "--"


def latex_per_run(rep):
    """Every run of the main-table configurations: seed, best epoch, val CER, test CER / WER [95% CI], skipped."""
    lines = [r"\begin{tabular}{llrrrrllr}", r"\toprule",
             r"Model & Split & Seed & Escape & Best & Val.\ CER & Test CER [95\% CI] & Test WER [95\% CI] & Skipped \\",
             r" & & & epoch & epoch & & & & \\",
             r"\midrule"]
    first = True
    for label, g in MAIN_TABLE:
        sel = sorted([r for r in rep if r["group"] == g], key=lambda r: (r["split"] != "HeldOutTrials", r["seed"]))
        if not sel:
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        for i, r in enumerate(sel):
            t = r["test"]
            lines.append(f"{tex(label) if i == 0 else ''} & {r['split'].replace('HeldOut', '')} & {r['seed']} & "
                         f"{escape_cell(r)} & {t['best_epoch']} & {pct(r['best'])}{'' if r['escaped'] else '*'} & "
                         f"{pct(t['cer'])} [{pct(t['cer_ci'][0])}, {pct(t['cer_ci'][1])}] & "
                         f"{pct(t['wer'])} [{pct(t['wer_ci'][0])}, {pct(t['wer_ci'][1])}] & {r['skipped']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% CER/WER in %; escape epoch = first epoch with validation CER < 40% (GRU runs; -- = never or MLP);",
              "% * = did not escape the plateau (best validation CER >= 40%); skipped = training batches skipped for a",
              "% non-finite gradient"]
    return "\n".join(lines)


def final_model_analysis(runs, out_dir):
    """For the final model's best-validation run on each split: CER by session and trial type, substitutions /
    insertions / deletions, the ten most frequent confusions, 5 lowest / median / highest-CER sentences, and a
    CSV of every test sentence (out_dir/test_sentences_<split>.csv, not committed)."""
    from collections import Counter
    from metrics import edit_ops
    lines = []
    for split in ["HeldOutTrials", "HeldOutBlocks"]:
        r = best_main_run(runs, split)
        if not r or "test" not in r:
            continue
        t, rows = r["test"], test_rows(r)
        lines += ["", f"## Final model, {split}: run {r['name']} (lowest validation CER of its seeds, "
                      f"{pct(r['best'])}%; test CER {pct(t['cer'])}%, WER {pct(t['wer'])}%)"]
        for key, title in [("by_session", "session"), ("by_condition", "trial type")]:
            lines += ["", f"**Test CER by {title}**", "", f"| {title.capitalize()} | Sentences | CER % | WER % |",
                      "|---|---|---|---|"]
            for g, v in sorted(t[key].items()):
                lines.append(f"| {g} | {v['n_sentences']} | {pct(v['cer'])} | {pct(v['wer'])} |")
        kinds, confusions = Counter(), Counter()
        for row in rows:
            ops = edit_ops(row["true_text"], row["decoded_text"])
            assert len(ops) == int(row["char_errors"]), row          # same count as the scorer
            for kind, a, b in ops:
                kinds[kind] += 1
                if kind == "sub":
                    confusions[(a, b)] += 1
        total = sum(kinds.values())
        n_chars = sum(int(row["n_chars"]) for row in rows)
        lines += ["", f"**Character errors**: {total} in {n_chars} true characters: "
                      f"{kinds['sub']} substitutions ({100 * kinds['sub'] / max(total, 1):.0f}%), "
                      f"{kinds['ins']} insertions ({100 * kinds['ins'] / max(total, 1):.0f}%), "
                      f"{kinds['del']} deletions ({100 * kinds['del'] / max(total, 1):.0f}%) "
                      "(one minimum-cost alignment per sentence).", "",
                  "**Ten most frequent confusions** (true → decoded; `␣` = space)", "",
                  "| True | Decoded | Count |", "|---|---|---|"]
        show = lambda c: "␣" if c == " " else c
        for (a, b), n in confusions.most_common(10):
            lines.append(f"| `{show(a)}` | `{show(b)}` | {n} |")
        lines += ["", f"**Decoded test sentences** ({len(rows)} in total)", ""]
        for label, sel in example_picks(rows):
            lines += [f"*{label}*", ""]
            for row in sel:
                lines += [f"- CER {100 * row['cer']:.1f}% ({row['session']}, {row['condition']}, sentence {row['idx']})  ",
                          f"  true: `{row['true_text']}`  ", f"  decoded: `{row['decoded_text']}`"]
            lines.append("")
        path = os.path.join(out_dir, f"test_sentences_{split}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "session", "trial_type", "true_text", "decoded_text", "edit_distance", "length"])
            for row in rows:
                w.writerow([f"{row['session']}/{row['idx']}", row["session"], row["condition"], row["true_text"],
                            row["decoded_text"], row["char_errors"], row["n_chars"]])
        lines.append(f"Every test sentence: {path} (run {r['name']}; length = true characters incl. spaces).")
    return "\n".join(lines)


# ---------------------------------------------------------------- test (only with --with_test)
def test_tables(runs, out_dir):
    # Only the main-table runs are read; the test files of any other run (tuning-only, diagnostic,
    # superseded or excluded) are never opened. Nothing is opened unless all main-table runs have finished.
    groups = {g for _, g in MAIN_TABLE}
    rep = [r for r in runs if r["report"] and r["group"] in groups]
    if len(rep) != EXPECTED_MAIN_RUNS or not all(r["done"] for r in rep):
        raise SystemExit(f"expected {EXPECTED_MAIN_RUNS} finished main-table runs, found {len(rep)}; no test file opened")
    for r in runs:
        r.pop("test", None)
    for r in rep:
        r["test"] = json.load(open(os.path.join(r["dir"], "test_metrics.json")))
    # the tested checkpoint is the best-validation epoch (train.py); the log rounds CER to 4 decimals, so
    # report any disagreement instead of stopping
    mismatch = [f"{r['name']}: test file epoch {r['test']['best_epoch']}, log argmin {r['best_epoch']}"
                for r in rep if r["test"]["best_epoch"] != r["best_epoch"]]
    lines = ["# Test summary", "",
             "Each run's best-validation checkpoint, evaluated once on the test set at the end of training.",
             f"Mean ± std over escaped runs (escape decided on validation); {DAGGER_NOTE}.", "",
             "## Main table", "",
             "| Model | Split | Escaped | Test CER % | Test WER % |", "|---|---|---|---|---|"]
    for label, g, cells in main_rows(runs):
        for split in ["HeldOutTrials", "HeldOutBlocks"]:
            cer, wer, dagger, k, n = cells[split]
            mark = " †" if dagger else ""
            lines.append(f"| {label} | {split} | {k} of {n} | {mean_std(cer)}{mark} | {mean_std(wer)}{mark} |")
    for ref in REFERENCES:
        for split in ["HeldOutTrials", "HeldOutBlocks"]:
            if split in ref:
                c, cci, w, wci = ref[split]
                lines.append(f"| {ref['label']} ({ref['mark']}) | {split} | – | {c:.2f} [{cci[0]:.2f}, {cci[1]:.2f}] | "
                             f"{w:.2f} [{wci[0]:.2f}, {wci[1]:.2f}] |")
    lines += [""] + [f"({ref['mark']}) {ref['note']} Cite: {ref['cite']}." for ref in REFERENCES]
    if mlp_note(runs):
        lines += ["", "(‡) " + mlp_note(runs).replace("--", "–")]
    lines += ["", "Checkpoint check: " + ("; ".join(mismatch) if mismatch else
              f"for all {len(rep)} runs the tested checkpoint is the best-validation epoch in log.csv.")]
    lines += ["", "## Every run (95% bootstrap CI over test sentences)", "",
              "| Run | Configuration | Split | Seed | Escape epoch | Best epoch | Val CER % | Escaped | Test CER % [CI] | "
              "Test WER % [CI] | Skipped batches |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rep, key=lambda r: (group_key(r["group"]), r["split"], r["seed"])):
        t = r["test"]
        lines.append(f"| {r['name']} | {r['group']} | {r['split']} | {r['seed']} | {escape_cell(r).replace('--', '–')} | "
                     f"{t['best_epoch']} | "
                     f"{pct(r['best'])} | {'yes' if r['escaped'] else 'STUCK'} | "
                     f"{pct(t['cer'])} [{pct(t['cer_ci'][0])}, {pct(t['cer_ci'][1])}] | "
                     f"{pct(t['wer'])} [{pct(t['wer_ci'][0])}, {pct(t['wer_ci'][1])}] | {r['skipped']} |")
    lines.append(final_model_analysis(runs, out_dir))
    return "\n".join(lines), rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--slurm_logs", default="slurm_logs")
    p.add_argument("--out", default="results")
    p.add_argument("--fig_dir", default="figures", help="report and README figures (committed)")
    p.add_argument("--with_test", action="store_true", help="also write the test tables (only after 'open test')")
    a = p.parse_args()
    runs = load_runs(a.runs, a.slurm_logs)
    os.makedirs(a.out, exist_ok=True)
    text = validation_tables(runs, a.slurm_logs)
    made = [os.path.join(a.out, "figures", m) for m in figures(runs, os.path.join(a.out, "figures"))]
    made += [os.path.join(a.fig_dir, m) for m in report_figures(runs, a.fig_dir)]
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    open(os.path.join(a.out, "tables", "val_by_noise.tex"), "w").write(latex_val_table(runs) + "\n")
    text += "\n\nFigures: " + ", ".join(made) + "\nLaTeX: " + os.path.join(a.out, "tables", "val_by_noise.tex") + "\n"
    open(os.path.join(a.out, "validation_summary.md"), "w").write(text)
    print(text)
    if a.with_test:
        t, rep = test_tables(runs, a.out)                    # also loads r["test"] for the LaTeX tables
        open(os.path.join(a.out, "test_summary.md"), "w").write(t)
        open(os.path.join(a.out, "tables", "main_results.tex"), "w").write(latex_main_table(runs) + "\n")
        open(os.path.join(a.out, "tables", "per_run.tex"), "w").write(latex_per_run(rep) + "\n")
        open(os.path.join(a.out, "tables", "decoded_examples.tex"), "w").write(latex_decoded(runs) + "\n")
        print("\n" + t)


if __name__ == "__main__":
    main()
