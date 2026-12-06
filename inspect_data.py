"""Inspect the raw Handwriting BCI data before preprocessing.

Checks:
  1. variables, shapes and a few example strings in sentences.mat / singleLetters.mat
  2. the 31 characters in rnn_charMapASCII and their order
  3. that each row of neuralActivityCube starts at the go cue
  4. whether split indices are 0- or 1-based, and whether excluded sentences are in the splits
  5. counts and statistics for the report's Data section, plus a sentence-length histogram

Usage:  python inspect_data.py [--raw data/raw/handwritingBCIData]
"""
import argparse
import os
from collections import Counter, defaultdict

import numpy as np
import scipy.io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- helpers
def to_str(a):
    """loadmat returns a MATLAB string as e.g. array(['abc'], dtype='<U3'),
    and a cell of strings as an object array of those. Unwrap to a plain str."""
    a = np.asarray(a)
    if a.size == 0:
        return ""
    if a.dtype == object:
        return to_str(a.ravel()[0])
    return str(a.ravel()[0])


def str_list(a):
    """Cell array of strings (S x 1) -> list of S Python strings."""
    return [to_str(e) for e in np.asarray(a, dtype=object).ravel()]


def ints(a):
    return np.asarray(a).ravel().astype(np.int64)


def session_names(raw):
    ds = os.path.join(raw, "Datasets")
    return sorted(d for d in os.listdir(ds)
                  if os.path.exists(os.path.join(ds, d, "sentences.mat")))


def load_session(raw, name):
    d = os.path.join(raw, "Datasets", name)
    return (scipy.io.loadmat(os.path.join(d, "sentences.mat")),
            scipy.io.loadmat(os.path.join(d, "singleLetters.mat")))


def describe(mat, title):
    print(f"\n--- {title} ---")
    for k in sorted(mat):
        if k.startswith("__"):
            continue
        v = mat[k]
        print(f"  {k:28s} {str(getattr(v, 'shape', '')):18s} {getattr(v, 'dtype', type(v))}")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/handwritingBCIData")
    p.add_argument("--fig_dir", default="docs/figures")
    args = p.parse_args()

    names = session_names(args.raw)
    print(f"Sessions with sentences.mat: {len(names)}")
    for n in names:
        print("  ", n)

    parts = {}
    for split in ["HeldOutTrials", "HeldOutBlocks"]:
        f = os.path.join(args.raw, "RNNTrainingSteps", f"trainTestPartitions_{split}.mat")
        parts[split] = scipy.io.loadmat(f)
        keys = sorted(k for k in parts[split] if not k.startswith("__"))
        print(f"\n{split}: {len(keys)} keys, e.g. {keys[:4]}")

    char_map = None
    rows = []                      # one dict per sentence (all 1000, incl. excluded)
    gocue_offsets = Counter()      # which offset makes cube == time series
    end_minus_go = Counter()       # (sentenceEndTimeBin - goCue) - numTimeBins
    split_report = []

    for s_i, name in enumerate(names):
        sent, sl = load_session(args.raw, name)
        if s_i == 0:
            describe(sent, f"{name}/sentences.mat")
            describe(sl, f"{name}/singleLetters.mat (cube_* variables omitted below)")

        cube = sent["neuralActivityCube"]
        n_bins = ints(sent["numTimeBinsPerSentence"])
        text = str_list(sent["intendedText"])
        cond = str_list(sent["sentenceCondition"])
        excl = ints(sent["excludedSentences"])
        blocks = ints(sent["sentenceBlockNums"])
        go = ints(sent["goCueOnsetTimeBin"])
        end = ints(sent["sentenceEndTimeBin"])
        ts = sent["neuralActivityTimeSeries"]
        S = cube.shape[0]

        # --- character map (should be identical in every session)
        cm = to_str(sent["rnn_charMapASCII"])
        if char_map is None:
            char_map = cm
            print(f"\nrnn_charMapASCII raw: type={type(sent['rnn_charMapASCII'])}, "
                  f"shape={sent['rnn_charMapASCII'].shape}, dtype={sent['rnn_charMapASCII'].dtype}")
        assert cm == char_map, f"char map differs in {name}: {cm!r}"

        if s_i == 0:
            print(f"\nExamples from {name} (cube {cube.shape}):")
            for i in range(3):
                print(f"  [{i}] bins={n_bins[i]} cond={cond[i]!r} excl={excl[i]} block={blocks[i]}")
                print(f"       intendedText={text[i]!r}")
            print(f"  singleLetters blockList={ints(sl['blockList'])}, "
                  f"meansPerBlock {sl['meansPerBlock'].shape}, stdAcrossAllData {sl['stdAcrossAllData'].shape}")
            print(f"  sentences blockList={ints(sent['blockList'])}")
            print(f"  goCueOnsetTimeBin[:3]={go[:3]}, sentenceEndTimeBin[:3]={end[:3]}, "
                  f"time series {ts.shape}")

        # --- go-cue check: does cube[i, :n] equal the time series starting at go[i] + off?
        for i in range(S):
            n = n_bins[i]
            match = [off for off in (-1, 0, 1)
                     if go[i] + off >= 0 and go[i] + off + n <= ts.shape[0]
                     and np.array_equal(cube[i, :n], ts[go[i] + off: go[i] + off + n])]
            gocue_offsets[tuple(match)] += 1
            end_minus_go[int(end[i] - go[i] - n)] += 1

        # --- split indices
        for split, pm in parts.items():
            tr = ints(pm[f"{name}_train"])
            te = ints(pm[f"{name}_test"])
            allidx = np.concatenate([tr, te])
            excl_set = set(np.flatnonzero(excl == 1))
            split_report.append(dict(
                split=split, session=name, S=S, n_excl=len(excl_set),
                n_train=len(tr), n_test=len(te), min=allidx.min(), max=allidx.max(),
                overlap=len(set(tr) & set(te)), union=len(set(allidx)),
                excl_in_0based=len(excl_set & set(allidx)),
                excl_in_1based=len(excl_set & set(allidx - 1)),
                missing_usable_0based=len(set(range(S)) - excl_set - set(allidx)),
            ))

        for i in range(S):
            rows.append(dict(session=s_i, name=name, idx=i, text=text[i], cond=cond[i],
                             excl=int(excl[i]), bins=int(n_bins[i])))

    # ------------------------------------------------------------ 1. char map
    print("\n=== Character map ===")
    print(f"rnn_charMapASCII = {char_map!r}  (length {len(char_map)})")
    for k, c in enumerate(char_map):
        print(f"  {k + 1:2d} {c!r}", end="\n" if (k + 1) % 8 == 0 else "")
    print()
    used = Counter("".join(r["text"] for r in rows if not r["excl"]))
    print(f"Characters used in usable intendedText: {len(used)}; "
          f"not in map: {sorted(set(used) - set(char_map))}; "
          f"in map but never used: {sorted(set(char_map) - set(used))}")
    print(f"  counts of special chars: " +
          ", ".join(f"{c!r}:{used.get(c, 0)}" for c in ">~,'?# ."))

    # ------------------------------------------------------------ 2. go cue
    print("\n=== Does neuralActivityCube start at the go cue? ===")
    print("  offsets (from goCueOnsetTimeBin, 0-based indexing of the time series) "
          "at which cube[i,:n] == timeSeries[go+off : go+off+n]:")
    for k, v in sorted(gocue_offsets.items(), key=lambda kv: -kv[1]):
        print(f"    {list(k)}: {v} sentences")
    print(f"  sentenceEndTimeBin - goCue - numTimeBins: {dict(end_minus_go)}")

    # ------------------------------------------------------------ 3. splits
    print("\n=== Split indices ===")
    hdr = ("split", "session", "S", "n_excl", "n_train", "n_test", "min", "max", "overlap",
           "union", "excl_in_0based", "excl_in_1based", "missing_usable_0based")
    print("  " + " ".join(f"{h:>14s}" if i > 1 else f"{h:>14s}" for i, h in enumerate(hdr)))
    for r in split_report:
        print("  " + " ".join(f"{str(r[h]):>14s}" for h in hdr))

    # ------------------------------------------------------------ 4. counts
    print("\n=== Counts ===")
    usable = [r for r in rows if not r["excl"]]
    print(f"sessions: {len(names)}; sentences: {len(rows)}; excluded: {len(rows) - len(usable)}; "
          f"usable: {len(usable)}; characters (usable, incl. '>' spaces): "
          f"{sum(len(r['text']) for r in usable)}")

    conds = sorted(set(r["cond"] for r in rows))
    print("\nUsable sentences per session and condition (excluded in parentheses):")
    print(f"  {'session':14s}" + "".join(f"{c[:14]:>16s}" for c in conds) + f"{'total':>8s}")
    for name in names:
        line = f"  {name:14s}"
        for c in conds:
            u = sum(1 for r in rows if r["name"] == name and r["cond"] == c and not r["excl"])
            e = sum(1 for r in rows if r["name"] == name and r["cond"] == c and r["excl"])
            line += f"{(str(u) + (f' ({e})' if e else '')) if (u or e) else '-':>16s}"
        tot_u = sum(1 for r in rows if r["name"] == name and not r["excl"])
        tot_e = sum(1 for r in rows if r["name"] == name and r["excl"])
        print(line + f"{f'{tot_u} ({tot_e})':>8s}")
    line = f"  {'total':14s}"
    for c in conds:
        line += f"{sum(1 for r in usable if r['cond'] == c):>16d}"
    print(line + f"{len(usable):>8d}")

    print("\nTrain/test sizes per split (usable sentences, i.e. excluded removed):")
    for split in parts:
        tr_tot = te_tot = 0
        for name in names:
            excl_idx = {r["idx"] for r in rows if r["name"] == name and r["excl"]}
            tr = [i for i in ints(parts[split][f"{name}_train"]) if i not in excl_idx]
            te = [i for i in ints(parts[split][f"{name}_test"]) if i not in excl_idx]
            tr_tot += len(tr)
            te_tot += len(te)
            print(f"  {split:14s} {name}: train {len(tr):4d}  test {len(te):4d}")
        print(f"  {split:14s} TOTAL: train {tr_tot}  test {te_tot}")

    print("\nSplit membership by condition (usable sentences: train / test / in neither):")
    for split in parts:
        member = {}
        for name in names:
            for i in ints(parts[split][f"{name}_train"]):
                member[(name, i)] = "train"
            for i in ints(parts[split][f"{name}_test"]):
                member[(name, i)] = "test"
        print(f"  {split}")
        for c in conds:
            k = Counter(member.get((r["name"], r["idx"]), "neither") for r in usable if r["cond"] == c)
            print(f"    {c:22s} {k['train']:4d} / {k['test']:4d} / {k['neither']:4d}")

    print("\nSentences ending in '~' (period) by condition, and all-1000 character count:")
    for c in conds:
        sel = [r for r in usable if r["cond"] == c]
        print(f"  {c:22s} {sum(r['text'].endswith('~') for r in sel):4d} of {len(sel)}")
    print(f"  characters in all {len(rows)} sentences (incl. excluded): "
          f"{sum(len(r['text']) for r in rows)}")

    # ------------------------------------------------------------ 5. statistics
    print("\n=== Sentence statistics (usable sentences) ===")
    n_chars = np.array([len(r["text"]) for r in usable])
    n_words = np.array([len(r["text"].split(">")) for r in usable])
    secs = np.array([r["bins"] * 0.01 for r in usable])
    cpm = n_chars / (secs / 60)

    def summ(x, unit):
        return (f"mean {x.mean():.1f}, median {np.median(x):.1f}, min {x.min():.1f}, "
                f"max {x.max():.1f} {unit}")
    print(f"length:   {summ(n_chars, 'chars')}")
    print(f"words:    {summ(n_words, 'words')}")
    print(f"duration: {summ(secs, 's')}   total {secs.sum() / 60:.1f} min")
    print(f"speed:    {summ(cpm, 'chars/min')}   overall {n_chars.sum() / (secs.sum() / 60):.1f} chars/min")
    print("\nBy condition:  n | mean chars | mean s | overall chars/min")
    for c in conds:
        sel = np.array([r["cond"] == c for r in usable])
        if sel.any():
            print(f"  {c:22s} {sel.sum():4d} | {n_chars[sel].mean():6.1f} | {secs[sel].mean():6.1f} | "
                  f"{n_chars[sel].sum() / (secs[sel].sum() / 60):6.1f}")

    # CTC needs T >= target length + number of adjacent repeated characters
    need = np.array([len(r["text"]) + sum(a == b for a, b in zip(r["text"], r["text"][1:]))
                     for r in usable])
    bins = np.array([r["bins"] for r in usable])
    for b, ms in [(1, 10), (2, 20)]:
        ratio = (bins // b) / need
        print(f"CTC at {ms} ms: time steps per required step: min {ratio.min():.1f}, "
              f"median {np.median(ratio):.1f}; infeasible sentences: {(ratio < 1).sum()}")

    # ------------------------------------------------------------ figure
    os.makedirs(args.fig_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].hist(n_chars, bins=30, color="#3b6ea5", edgecolor="white")
    ax[0].set_xlabel("sentence length (characters, incl. spaces)")
    ax[0].set_ylabel("number of sentences")
    ax[1].hist(secs, bins=30, color="#3b6ea5", edgecolor="white")
    ax[1].set_xlabel("sentence duration (s)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{len(usable)} usable sentences, {len(names)} sessions", fontsize=10)
    fig.tight_layout()
    out = os.path.join(args.fig_dir, "sentence_lengths.png")
    fig.savefig(out, dpi=150)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
