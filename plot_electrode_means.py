"""Mean firing rate per electrode in one block (figures/electrode_means.pdf, for the report's Data section).

Rate in Hz = mean threshold-crossing count per 10 ms bin x 100, over every bin of the block in the raw
(unnormalized) continuous time series. Default: session t5.2019.05.08, block 5 (a single-letter block, as in the
proposal).

python plot_electrode_means.py [--session t5.2019.05.08] [--block 5]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io

from inspect_data import ints


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/handwritingBCIData")
    p.add_argument("--session", default="t5.2019.05.08")
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--out", default="figures/electrode_means.pdf")
    a = p.parse_args()

    # the block is in whichever file lists it (single-letter or sentence blocks)
    for fname in ["singleLetters.mat", "sentences.mat"]:
        m = scipy.io.loadmat(os.path.join(a.raw, "Datasets", a.session, fname),
                             variable_names=["neuralActivityTimeSeries", "blockNumsTimeSeries", "blockList",
                                             "meansPerBlock"])
        if a.block in ints(m["blockList"]):
            break
    else:
        raise SystemExit(f"block {a.block} not found in {a.session}")
    counts = m["neuralActivityTimeSeries"][ints(m["blockNumsTimeSeries"]) == a.block].astype(np.float64)
    rate = counts.mean(axis=0) * 100                   # counts per 10 ms bin -> per second
    avg = rate.mean()
    lo, hi = int(np.argmin(rate)), int(np.argmax(rate))
    print(f"{a.session} block {a.block} ({fname}): {len(counts)} bins of 10 ms = {len(counts) / 100:.1f} s")
    print(f"average over {len(rate)} electrodes: {avg:.2f} Hz; median {np.median(rate):.2f} Hz")
    print(f"lowest:  electrode {lo + 1} (index {lo}) {rate[lo]:.2f} Hz")
    print(f"highest: electrode {hi + 1} (index {hi}) {rate[hi]:.2f} Hz")
    print(f"electrodes below 20 Hz: {(rate < 20).sum()}; above 60 Hz: {(rate > 60).sum()}")
    print(f"electrodes below 1 Hz: {(rate < 1).sum()}; 1-96 mean {rate[:96].mean():.2f} Hz, 97-192 mean {rate[96:].mean():.2f} Hz")
    if "meansPerBlock" in m:                           # cross-check with the dataset's own block means
        row = m["meansPerBlock"][list(ints(m["blockList"])).index(a.block)]
        print(f"max |difference| from meansPerBlock x 100: {np.abs(row * 100 - rate).max():.2e} Hz")

    style = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
             "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
             "axes.labelcolor": "#191919", "axes.spines.top": False, "axes.spines.right": False,
             "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.0, 1.4))
        ax.bar(np.arange(1, len(rate) + 1), rate, width=1.0, color="#257de0", linewidth=0)
        ax.axhline(avg, color="#191919", lw=0.8, ls="--")
        ax.text(len(rate) + 1, avg, f" mean\n {avg:.1f} Hz", va="center", ha="left", fontsize=8, color="#191919")
        ax.set_xlim(0.5, len(rate) + 0.5)
        ax.set_xticks([1, 48, 96, 144, 192])
        ax.set_xlabel("electrode", labelpad=1)
        ax.set_ylabel("rate (Hz)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        fig.tight_layout(pad=0.2)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        fig.savefig(a.out)
        fig.savefig(a.out.replace(".pdf", ".png"), dpi=300)
    print(f"wrote {a.out} (and .png)")


if __name__ == "__main__":
    main()
