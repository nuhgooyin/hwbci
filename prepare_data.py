"""Preprocess the raw Handwriting BCI data into one file.

For each of the 10 sessions with sentences.mat (following normalizeSentenceDataCube in the
original dataPreprocessing.py):
  1. x = neuralActivityCube as float
  2. subtract the meansPerBlock row of the closest single-letter block (by block number)
  3. divide by singleLetters stdAcrossAllData
  4. cut each sentence to numTimeBinsPerSentence (the rest of the row is the next sentence)
  5. skip excluded sentences
  6. target y = 1 + index of each character in rnn_charMapASCII (0 is the CTC blank)

Output (10 ms bins; the data loader does 20 ms binning):
  data/processed/hwbci.pt = {
      "sentences": list of {x: float16 (T,192), y: int64 (L,), text, session, idx, condition},
      "splits": {"HeldOutTrials": {"train": [...], "test": [...]}, "HeldOutBlocks": {...}},
                 # positions in "sentences"; split indices in the .mat files are 0-based
      "single_letters": list like "sentences" (1 s from the go cue, one character each),
                        used only for training with train.py --single_letters,
      "sessions": [10 session names], "char_map": str (31 chars), "bin_ms": 10 }

Usage:  python prepare_data.py [--raw data/raw/handwritingBCIData] [--out data/processed/hwbci.pt]
"""
import argparse
import os

import numpy as np
import scipy.io
import torch

from inspect_data import ints, load_session, session_names, str_list, to_str


def normalize_session(sent, sl):
    """Block-wise mean subtraction and division by the per-electrode std, both taken
    from the single-letter data (neural data only, never labels)."""
    cube = sent["neuralActivityCube"].astype(np.float64)        # (S, T_max, 192)
    sent_blocks = ints(sent["sentenceBlockNums"])
    sl_blocks = ints(sl["blockList"])
    mapping = {}
    for b in ints(sent["blockList"]):
        closest = int(np.argmin(np.abs(sl_blocks - b)))         # first one on ties, as in the original
        cube[sent_blocks == b] -= sl["meansPerBlock"][closest][None, None, :]
        mapping[int(b)] = int(sl_blocks[closest])
    assert set(sent_blocks) <= set(mapping), "a sentence's block is missing from blockList"
    std = sl["stdAcrossAllData"].ravel()                        # (192,)
    assert std.min() > 0, "zero std on some electrode"
    return cube / std[None, None, :], mapping


# singleLetters.mat names characters by these words (characterDefinitions.py in the original code)
LETTER_NAMES = {"greaterThan": ">", "comma": ",", "apostrophe": "'", "tilde": "~", "questionMark": "?"}
GO_PERIOD_BINS = 100     # the go period lasts 1 s; the next trial's delay period starts right after


def single_letter_trials(sl, s_i, char_to_id):
    """One training example per single-letter trial: 1 s of data from the go cue, normalized as the
    original does for single letters (subtract the mean of the trial's own block, divide by the std)."""
    cues = str_list(sl["characterCues"])
    go = ints(sl["goPeriodOnsetTimeBin"])             # 1-based, like goCueOnsetTimeBin
    ts = sl["neuralActivityTimeSeries"].astype(np.float64)
    block_of_bin = ints(sl["blockNumsTimeSeries"])
    block_row = {b: r for r, b in enumerate(ints(sl["blockList"]))}
    std = sl["stdAcrossAllData"].ravel()
    out = []
    for t, cue in enumerate(cues):
        if cue == "doNothing":
            continue
        char = LETTER_NAMES.get(cue, cue)
        start = go[t] - 1                              # 0-based index of the go cue
        x = ts[start:start + GO_PERIOD_BINS]
        x = (x - sl["meansPerBlock"][block_row[block_of_bin[start]]]) / std
        out.append({"x": torch.from_numpy(x.astype(np.float16)),
                    "y": torch.tensor([char_to_id[char]], dtype=torch.long),
                    "text": char, "session": s_i, "idx": t, "condition": "Single letter"})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/handwritingBCIData")
    p.add_argument("--out", default="data/processed/hwbci.pt")
    args = p.parse_args()

    names = session_names(args.raw)
    assert len(names) == 10, names
    parts = {s: scipy.io.loadmat(os.path.join(args.raw, "RNNTrainingSteps",
                                              f"trainTestPartitions_{s}.mat"))
             for s in ["HeldOutTrials", "HeldOutBlocks"]}

    sentences = []
    letters = []
    position = {}                     # (session, idx) -> position in `sentences`
    char_map = None
    for s_i, name in enumerate(names):
        sent, sl = load_session(args.raw, name)
        cm = to_str(sent["rnn_charMapASCII"])
        char_map = char_map or cm
        assert cm == char_map and len(cm) == 31
        char_to_id = {c: k + 1 for k, c in enumerate(char_map)}   # 0 = blank

        X, mapping = normalize_session(sent, sl)
        n_bins = ints(sent["numTimeBinsPerSentence"])
        excl = ints(sent["excludedSentences"])
        text = str_list(sent["intendedText"])
        cond = str_list(sent["sentenceCondition"])

        kept = 0
        for i in range(X.shape[0]):
            if excl[i] == 1:
                continue
            x = X[i, :n_bins[i], :]
            assert np.abs(x).max() < 6e4, "value would overflow float16"
            position[(s_i, i)] = len(sentences)
            sentences.append({
                "x": torch.from_numpy(x.astype(np.float16)),
                "y": torch.tensor([char_to_id[c] for c in text[i]], dtype=torch.long),
                "text": text[i],
                "session": s_i,
                "idx": i,
                "condition": cond[i],
            })
            kept += 1
        letters += single_letter_trials(sl, s_i, char_to_id)
        print(f"{name}: kept {kept}/{X.shape[0]}; sentence block -> single-letter block {mapping}")

    splits = {}
    for split, pm in parts.items():
        splits[split] = {}
        for part in ["train", "test"]:
            pos = []
            for s_i, name in enumerate(names):
                for i in ints(pm[f"{name}_{part}"]):       # 0-based (checked in inspect_data.py)
                    assert (s_i, i) in position, f"{split} {part} uses excluded sentence {name}[{i}]"
                    pos.append(position[(s_i, i)])
            splits[split][part] = pos
        print(f"{split}: train {len(splits[split]['train'])}, test {len(splits[split]['test'])}")

    allx = torch.cat([s["x"][::50].float() for s in sentences])   # subsample for a quick summary
    print(f"sentences saved: {len(sentences)}; normalized x: mean {allx.mean():.3f}, "
          f"std {allx.std():.3f}, min {allx.min():.2f}, max {allx.max():.2f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"single-letter trials saved: {len(letters)}")
    torch.save({"sentences": sentences, "single_letters": letters, "splits": splits, "sessions": names,
                "char_map": char_map, "bin_ms": 10}, args.out)
    print(f"Saved {args.out} ({os.path.getsize(args.out) / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
