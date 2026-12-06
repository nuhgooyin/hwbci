"""Draw the decoder's architecture (figures/architecture.pdf and .png) for the README and the report.

5.5 in wide (the report's text width) with all text at 8 pt, so it can be included at its natural size. Two rows:
the first runs left to right, the second continues right to left under it.

python plot_architecture.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# (title, detail, parameters, learned?)
BLOCKS = [
    ("Spike counts", "192 electrodes\n20 ms bins", "", False),
    ("Training noise", "white SD 0.6,\noffset SD 0.3,\nramped in over\nepochs 50–100;\ntraining only", "", False),
    ("Smoothing", "Gaussian,\nSD 40 ms, 9 taps\n(fixed)", "", False),
    ("Session layer", "Linear 192→192,\none per session,\nidentity init", "370,560", True),
    ("2-layer GRU", "512 units,\ndropout 0.3\nbetween layers", "2,660,352", True),
    ("Output layer", "Linear 512→32,\nlog-softmax", "16,416", True),
    ("CTC", "training: CTC loss\ntest: best-path\ndecoding", "", False),
]
FS = 8
W, H = 1.18, 1.1          # box size in inches
COL_X = [0.08 + i * 1.36 for i in range(4)]    # left edge of each column (inches)
ROW_Y = [1.4, 0.04]      # bottom edge of each row (inches)


def main():
    fig = plt.figure(figsize=(5.5, 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 5.5); ax.set_ylim(0, 2.54); ax.axis("off")
    # positions: row 0 columns 0-3 left to right, row 1 columns 3-1 right to left
    pos = [(COL_X[c], ROW_Y[0]) for c in range(4)] + [(COL_X[c], ROW_Y[1]) for c in (3, 2, 1)]
    for (title, detail, params, learned), (x, y) in zip(BLOCKS, pos):
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor="#e8f1fc" if learned else "#f2f2f2",
                                    edgecolor="#257de0" if learned else "#999999", linewidth=1))
        ax.text(x + W / 2, y + H - 0.07, title, ha="center", va="top", fontsize=FS, weight="bold", color="#191919")
        ax.text(x + W / 2, y + H - 0.25, detail, ha="center", va="top", fontsize=FS, color="#333333",
                linespacing=1.1)
        if params:
            ax.text(x + W / 2, y + 0.06, f"{params} params", ha="center", va="bottom", fontsize=FS,
                    color="#1757ac")
    arrow = dict(arrowstyle="-|>", color="#666666", lw=0.8, shrinkA=0, shrinkB=0)
    for i in range(len(BLOCKS) - 1):
        (x0, y0), (x1, y1) = pos[i], pos[i + 1]
        if y0 == y1 and x1 > x0:                                   # right
            ax.annotate("", xy=(x1, y0 + H / 2), xytext=(x0 + W, y0 + H / 2), arrowprops=arrow)
        elif y0 == y1:                                             # left
            ax.annotate("", xy=(x1 + W, y0 + H / 2), xytext=(x0, y0 + H / 2), arrowprops=arrow)
        else:                                                      # down
            ax.annotate("", xy=(x1 + W / 2, y1 + H), xytext=(x0 + W / 2, y0), arrowprops=arrow)
    ax.text(COL_X[0], ROW_Y[1] + H / 2, "Blue: learned\n(3,047,328 parameters\nin total, 10 sessions).\n"
            "Grey: fixed.", ha="left", va="center", fontsize=FS, color="#666666", linespacing=1.15)
    for ext in ["pdf", "png"]:
        fig.savefig(f"figures/architecture.{ext}", dpi=300)
    print("wrote figures/architecture.pdf and .png")


if __name__ == "__main__":
    main()
