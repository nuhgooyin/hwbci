"""Decoding and scoring.

- best_path_decode: argmax per time step -> merge repeats -> drop blanks -> characters
- score: CER / WER exactly as rnnEval.py in the original code
- bootstrap_ci: 95% confidence interval by resampling sentences

Run as a script for the sanity check: score the original real-time decoder's output
(rnn_decodedText) on the closed-loop copy-typing trials. Expected CER: roughly 5-6%.

Usage:  python metrics.py [--raw data/raw/handwritingBCIData]
"""
import argparse
import os

import numpy as np


# ---------------------------------------------------------------- decoding
def best_path_decode(log_probs, length, char_map):
    """log_probs: (T, 32) tensor or array for one sentence; only the first `length` steps count.
    Class 0 is the CTC blank, class k (1..31) is char_map[k - 1]."""
    best = log_probs[:length].argmax(-1).tolist()      # most likely class at each step
    out = []
    prev = 0
    for k in best:
        if k != prev and k != 0:                       # new symbol that isn't blank
            out.append(char_map[k - 1])
        prev = k                                       # a blank between repeats separates them ("l _ l")
    return "".join(out)


# ---------------------------------------------------------------- scoring
def clean_true(text):
    """Same steps as rnnEval.py for the true text."""
    return text.replace(" ", "").replace(">", " ").replace("~", ".").replace("#", "")


def clean_decoded(text):
    """Same steps as rnnEval.py for the decoded text."""
    return text.replace(">", " ").replace("~", ".")


def edit_distance(ref, hyp):
    """Levenshtein distance between two lists (insertions, deletions, substitutions all cost 1)."""
    prev = list(range(len(hyp) + 1))                   # distances for the empty prefix of ref
    for i in range(1, len(ref) + 1):
        cur = [i] + [0] * len(hyp)
        for j in range(1, len(hyp) + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur[j] = prev[j - 1]
            else:
                cur[j] = 1 + min(prev[j - 1], cur[j - 1], prev[j])   # substitution, insertion, deletion
        prev = cur
    return prev[-1]


def edit_ops(ref, hyp):
    """One minimum-cost alignment of ref -> hyp (for error analysis only; scoring uses edit_distance).
    Returns a list of ("sub", r, h), ("del", r, None) and ("ins", None, h); its length equals
    edit_distance(ref, hyp). Ties are broken in the order match/substitution, deletion, insertion."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:                              # walk back from the end
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                ops.append(("sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None))     # a true character the decoder left out
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))     # a decoded character that isn't in the true text
            j -= 1
    return ops[::-1]


def sentence_errors(true_text, decoded_text):
    """Error and length counts for one sentence: (char_errors, n_chars, word_errors, n_words)."""
    t = clean_true(true_text)
    d = clean_decoded(decoded_text)
    return (edit_distance(list(t), list(d)), len(t),
            edit_distance(t.strip().split(), d.strip().split()), len(t.strip().split()))


def score(true_texts, decoded_texts):
    """CER = total character errors / total true characters (summed over sentences); WER likewise.
    Also returns the per-sentence counts so callers can bootstrap or group them."""
    counts = np.array([sentence_errors(t, d) for t, d in zip(true_texts, decoded_texts)], dtype=float)
    if len(counts) == 0:
        counts = np.zeros((0, 4))
    return {
        "cer": float(counts[:, 0].sum() / max(counts[:, 1].sum(), 1)),     # plain floats: safe to
        "wer": float(counts[:, 2].sum() / max(counts[:, 3].sum(), 1)),     # torch.save and json.dump
        "n_sentences": len(counts),
        "char_errors": int(counts[:, 0].sum()), "n_chars": int(counts[:, 1].sum()),
        "word_errors": int(counts[:, 2].sum()), "n_words": int(counts[:, 3].sum()),
        "counts": counts,                     # (N, 4): char_err, n_chars, word_err, n_words
    }


def bootstrap_ci(counts, n_boot=10000, seed=0):
    """95% CI for CER and WER: resample sentences with replacement n_boot times and recompute
    the summed ratio each time; take the 2.5th and 97.5th percentiles."""
    rng = np.random.default_rng(seed)
    n = len(counts)
    idx = rng.integers(0, n, size=(n_boot, n))            # each row is one resampled test set
    s = counts[idx].sum(axis=1)                           # (n_boot, 4) summed counts
    cer = s[:, 0] / s[:, 1]
    wer = s[:, 2] / s[:, 3]
    return {"cer_ci": [float(np.percentile(cer, 2.5)), float(np.percentile(cer, 97.5))],
            "wer_ci": [float(np.percentile(wer, 2.5)), float(np.percentile(wer, 97.5))]}


# ---------------------------------------------------------------- sanity check
def main():
    from inspect_data import ints, session_names, str_list
    import scipy.io

    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/handwritingBCIData")
    args = p.parse_args()

    # small self-tests of decoding and edit distance
    cm = "abcdefghijklmnopqrstuvwxyz>,'~?"
    h, e, l, o = 8, 5, 12, 15
    assert best_path_decode(np.eye(32)[[h, h, 0, e, 0, l, 0, l, o, 0]], 10, cm) == "hello"
    assert best_path_decode(np.eye(32)[[l, l, l, o]], 4, cm) == "lo"
    assert edit_distance(list("kitten"), list("sitting")) == 3
    assert edit_distance("who is there".split(), "is there".split()) == 1
    assert edit_distance([], list("abc")) == 3

    rows = []
    for name in session_names(args.raw):
        m = scipy.io.loadmat(os.path.join(args.raw, "Datasets", name, "sentences.mat"),
                             variable_names=["intendedText", "rnn_decodedText",
                                             "sentenceCondition", "excludedSentences"])
        if m["rnn_decodedText"].size == 0:
            print(f"{name}: no rnn_decodedText (no real-time decoding this session)")
            continue
        true, dec = str_list(m["intendedText"]), str_list(m["rnn_decodedText"])
        cond, excl = str_list(m["sentenceCondition"]), ints(m["excludedSentences"])
        for i in range(len(true)):
            if not excl[i] and cond[i] in ("CL Corpus", "CL Pandarinath"):
                rows.append((name, true[i], dec[i]))

    print(f"\nSanity check: rnn_decodedText vs intendedText, {len(rows)} closed-loop copy trials")
    for t, d in [(r[1], r[2]) for r in rows[:3]]:
        print(f"  true: {clean_true(t)!r}\n  dec:  {clean_decoded(d)!r}")

    for label, strip in [("as scored by rnnEval.py", False), ("periods removed from both", True)]:
        t = [r[1].replace("~", "") if strip else r[1] for r in rows]
        d = [r[2].replace("~", "") if strip else r[2] for r in rows]
        res = score(t, d)
        ci = bootstrap_ci(res["counts"])
        print(f"\n{label}: CER {100 * res['cer']:.2f}% [{100 * ci['cer_ci'][0]:.2f}, {100 * ci['cer_ci'][1]:.2f}]"
              f"  WER {100 * res['wer']:.2f}% [{100 * ci['wer_ci'][0]:.2f}, {100 * ci['wer_ci'][1]:.2f}]"
              f"  ({res['char_errors']}/{res['n_chars']} chars, {res['word_errors']}/{res['n_words']} words)")

    # 2019.11.25 and 2019.12.09 were real-time decoding pilot days (readme); the paper's online
    # copy-typing numbers come from the five evaluation sessions 2019.12.11 - 2020.01.08
    pilot = ("t5.2019.11.25", "t5.2019.12.09")
    for label, sel in [("evaluation sessions only (no pilot days)", [r for r in rows if r[0] not in pilot]),
                       ("pilot days only", [r for r in rows if r[0] in pilot])]:
        res = score([r[1] for r in sel], [r[2] for r in sel])
        print(f"{label}: {len(sel)} trials  CER {100 * res['cer']:.2f}%  WER {100 * res['wer']:.2f}%")

    print("\nPer session (as scored by rnnEval.py):")
    for name in sorted(set(r[0] for r in rows)):
        sel = [r for r in rows if r[0] == name]
        res = score([r[1] for r in sel], [r[2] for r in sel])
        print(f"  {name}: {len(sel):3d} trials  CER {100 * res['cer']:5.2f}%  WER {100 * res['wer']:5.2f}%")


if __name__ == "__main__":
    main()
