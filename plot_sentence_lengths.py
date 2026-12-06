"""Histogram of sentence durations (figures/sentence_lengths.pdf, for the report's Data section).

Duration = number of 10 ms bins from the go cue to the end of the sentence (as in prepare_data.py), for the 967
usable sentences. Two colours: sentences in the official partitions (train or test of HeldOutTrials or
HeldOutBlocks) and the rest. Prints the numbers for the caption.

python plot_sentence_lengths.py [--data data/processed/hwbci.pt]
"""
import argparse
import collections
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

STYLE = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
         "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
         "axes.labelcolor": "#191919", "axes.spines.top": False, "axes.spines.right": False,
         "legend.frameon": False, "pdf.fonttype": 42}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/hwbci.pt")
    p.add_argument("--out", default="figures/sentence_lengths.pdf")
    a = p.parse_args()
    d = torch.load(a.data)
    sentences = d["sentences"]
    in_split = set()
    for split in d["splits"].values():
        in_split |= {int(i) for i in split["train"]} | {int(i) for i in split["test"]}
    secs = np.array([len(s["x"]) * d["bin_ms"] / 1000 for s in sentences])
    inside = np.array([i in in_split for i in range(len(sentences))])
    cond = np.array([s["condition"] for s in sentences])

    print(f"{len(sentences)} usable sentences: {inside.sum()} in the partitions, {(~inside).sum()} not")
    print(f"in the partitions: mean {secs[inside].mean():.1f} s, median {np.median(secs[inside]):.1f} s, "
          f"min {secs[inside].min():.1f} s, max {secs[inside].max():.1f} s")
    print(f"not in the partitions: mean {secs[~inside].mean():.1f} s, max {secs[~inside].max():.1f} s")
    print("trial types (in partitions / not):",
          {c: (int((inside & (cond == c)).sum()), int((~inside & (cond == c)).sum())) for c in sorted(set(cond))})
    for c in sorted(set(cond)):
        x = secs[cond == c]
        print(f"  {c:22s} n={len(x):3d}  mean {x.mean():5.1f} s  median {np.median(x):5.1f}  "
              f"range {x.min():.1f}-{x.max():.1f} s  in partitions: {int(inside[cond == c].sum())}")
    mem = secs[cond == "OL Copy from Memory"]
    print(f"copy from memory: {(mem < 10).sum()} of {len(mem)} under 10 s; "
          f"share of all sentences under 10 s that are copy from memory: "
          f"{(mem < 10).sum()} of {(secs < 10).sum()}")

    edges = np.arange(0, np.ceil(secs.max() / 5) * 5 + 5, 5)          # 5 s bins
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(2.4, 1.4))
        ax.hist([secs[inside], secs[~inside]], bins=edges, stacked=True, color=["#257de0", "#f47230"],
                label=["in partitions", "other"], edgecolor="white", linewidth=0.3)
        ax.set_xlim(0, edges[-1])
        ax.set_xlabel("duration (s)", labelpad=1)
        ax.set_ylabel("sentences")
        ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", handlelength=1.0, handletextpad=0.4, borderaxespad=0.1)
        fig.tight_layout(pad=0.2)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        fig.savefig(a.out)
        fig.savefig(a.out.replace(".pdf", ".png"), dpi=300)
    print(f"wrote {a.out} (and .png)")
    print("5 s bins with copy from memory:", sorted(collections.Counter(int(s // 5) * 5 for s in mem).items()))


if __name__ == "__main__":
    main()
