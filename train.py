"""Train the CTC decoder on one official split.

python train.py --data data/processed/hwbci.pt --split HeldOutTrials|HeldOutBlocks --seed 0 \
    --encoder gru --input_layer per_session --bin_ms 20 --hidden 512 --lr 1e-3 --lr_min 1e-5 \
    --max_epochs 600 --patience 600 --run_name <unique-name> --out_dir runs [--no_aug]

The learning rate follows a cosine curve from --lr (epoch 1) down to --lr_min (last epoch).
Optional --noise_warmup HOLD END: no training noise up to epoch HOLD, then both noise SDs rise linearly to their
full value at epoch END (logged as aug_scale in log.csv).

Writes runs/<run_name>/: config.json, log.csv, last.pt (every epoch), best.pt (best validation CER),
and at the end test_metrics.json + test_decoded.csv. If last.pt exists, the run resumes from it.

Debug mode: --overfit N trains and validates on the same N training sentences, without
augmentation, and skips the test set.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from metrics import best_path_decode, bootstrap_ci, score
from model import Decoder, count_parameters

BATCH_SIZE = 16
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
VAL_FRACTION = 0.1
VAL_SEED = 0            # fixed, so every run uses the same validation sentences
SHOW_EVERY = 5          # print decoded validation examples every this many epochs


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/hwbci.pt")
    p.add_argument("--split", choices=["HeldOutTrials", "HeldOutBlocks"], default="HeldOutTrials")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoder", choices=["gru", "mlp"], default="gru")
    p.add_argument("--input_layer", choices=["per_session", "shared"], default="per_session")
    p.add_argument("--bin_ms", type=int, choices=[10, 20, 40, 80], default=20,
                   help="time step: average this many ms of 10 ms bins (smoothing stays --smooth_ms in real time)")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate at the first epoch")
    p.add_argument("--lr_min", type=float, default=1e-5, help="learning rate at the last epoch (cosine decay)")
    p.add_argument("--max_epochs", type=int, default=600)
    p.add_argument("--patience", type=int, default=600, help="early stopping; equal to max_epochs = off")
    p.add_argument("--noise_sd", type=float, default=1.2, help="white noise SD on every input value")
    p.add_argument("--offset_sd", type=float, default=0.6, help="constant offset SD per electrode per sentence")
    p.add_argument("--smooth_ms", type=float, default=40,
                   help="SD of the fixed Gaussian input smoothing in ms (0 = off); original: 40")
    p.add_argument("--no_aug", action="store_true")
    p.add_argument("--noise_warmup", type=int, nargs=2, metavar=("HOLD", "END"), default=None,
                   help="scale both noise SDs by 0 up to epoch HOLD, rising linearly to 1 at epoch END (default: off)")
    p.add_argument("--single_letters", action="store_true",
                   help="add the single-letter trials (1 s, one character each) to the training set only")
    p.add_argument("--overfit", type=int, default=0, help="debug: train = validation = this many sentences")
    p.add_argument("--run_name", required=True)
    p.add_argument("--out_dir", default="runs")
    return p.parse_args()


# ---------------------------------------------------------------- data
def bin_time(x, bin_ms):
    """x: (T, 192) float16 at 10 ms. Average each group of n = bin_ms / 10 consecutive bins (as the
    original's binTensor does for n = 2); a last incomplete group is dropped."""
    n = bin_ms // 10
    if n == 1:
        return x
    T = x.shape[0] // n
    return x[:n * T].float().reshape(T, n, x.shape[1]).mean(dim=1).half()


def load_data(args):
    data = torch.load(args.data)
    sentences, split = data["sentences"], data["splits"][args.split]
    n_sessions = len(data["sessions"])

    # validation: 10% of each session's training sentences, chosen with a fixed seed
    rng = np.random.RandomState(VAL_SEED)
    train_pos, val_pos = [], []
    for s in range(n_sessions):
        pos = [p for p in split["train"] if sentences[p]["session"] == s]
        if not pos:
            continue
        pos = [int(p) for p in rng.permutation(pos)]
        n_val = max(1, round(VAL_FRACTION * len(pos)))
        val_pos += pos[:n_val]
        train_pos += pos[n_val:]
    test_pos = list(split["test"])

    if args.overfit:
        train_pos = sorted(train_pos)[:args.overfit]
        val_pos, test_pos = train_pos, []

    def prepare(example):
        example = dict(example)                                  # copy, then bin time
        example["x"] = bin_time(example["x"], args.bin_ms)
        example["session_name"] = data["sessions"][example["session"]]
        return example

    train = [prepare(sentences[p]) for p in train_pos]
    if args.single_letters:                                      # training set only
        train += [prepare(letter) for letter in data["single_letters"]]
    val = [prepare(sentences[p]) for p in val_pos]
    test = [prepare(sentences[p]) for p in test_pos]
    return train, val, test, data["char_map"], n_sessions


def make_batches(items, shuffle):
    """Group sentences of similar length into batches (less padding). When shuffling, lengths get
    random +-20% jitter first, so batch contents change from epoch to epoch."""
    lengths = torch.tensor([len(it["x"]) for it in items], dtype=torch.float)
    if shuffle:
        lengths = lengths * (0.8 + 0.4 * torch.rand(len(items)))
    order = torch.argsort(lengths).tolist()
    batches = [order[i:i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]
    if shuffle:
        batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]
    return batches


def collate(items, idx, device):
    """Pad a batch with zeros at the end. Returns x (B, T_max, 192), the true lengths,
    the targets concatenated into one 1-D tensor, the target lengths, and the session ids."""
    xs = [items[i]["x"] for i in idx]
    lengths = torch.tensor([len(x) for x in xs])
    x = torch.zeros(len(xs), int(lengths.max()), xs[0].shape[1])
    for b, xi in enumerate(xs):
        x[b, :len(xi)] = xi.float()
    y = torch.cat([items[i]["y"] for i in idx])
    y_lengths = torch.tensor([len(items[i]["y"]) for i in idx])
    session = torch.tensor([items[i]["session"] for i in idx])
    return x.to(device), lengths.to(device), y.to(device), y_lengths.to(device), session.to(device)


def augment(x, lengths, noise_sd, offset_sd):
    """Training-only noise: independent white noise on every value, plus one random offset
    per sentence and electrode that stays constant over time (mimics slow drift).
    Padding stays zero, so the smoothing sees the same zero padding as at test time."""
    white = torch.randn_like(x) * noise_sd
    offset = torch.randn(x.shape[0], 1, x.shape[2], device=x.device) * offset_sd
    real_steps = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]).float()
    return x + (white + offset) * real_steps[:, :, None]


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def decode_all(model, items, char_map, ctc, device):
    """Decode every sentence (no augmentation). Returns decoded strings in item order and mean loss."""
    model.eval()
    decoded = [None] * len(items)
    losses = []
    for idx in make_batches(items, shuffle=False):
        x, lengths, y, y_lengths, session = collate(items, idx, device)
        log_probs = model(x, session)
        losses.append(ctc(log_probs.transpose(0, 1), y, lengths, y_lengths).item())
        for b, i in enumerate(idx):
            decoded[i] = best_path_decode(log_probs[b].cpu(), int(lengths[b]), char_map)
    model.train()
    return decoded, float(np.mean(losses))


def show_examples(items, decoded, n=3):
    for it, d in list(zip(items, decoded))[:n]:
        print(f"    target:  {it['text'].replace('>', ' ').replace('~', '.')}")
        print(f"    decoded: {d.replace('>', ' ').replace('~', '.')!s}")


def evaluate_test(model, test, char_map, ctc, device, run_dir, best_epoch, best_cer):
    decoded, _ = decode_all(model, test, char_map, ctc, device)
    res = score([it["text"] for it in test], decoded)
    counts = res.pop("counts")
    res.update(bootstrap_ci(counts))
    res["best_epoch"], res["best_val_cer"] = best_epoch, best_cer
    for key in ["session_name", "condition"]:
        groups = {}
        for g in sorted(set(it[key] for it in test)):
            sel = [i for i, it in enumerate(test) if it[key] == g]
            r = score([test[i]["text"] for i in sel], [decoded[i] for i in sel])
            groups[g] = {"cer": r["cer"], "wer": r["wer"], "n_sentences": r["n_sentences"]}
        res["by_" + key.replace("_name", "")] = groups
    with open(os.path.join(run_dir, "test_metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(run_dir, "test_decoded.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "idx", "condition", "true_text", "decoded_text", "char_errors", "n_chars"])
        for it, d, c in zip(test, decoded, counts):
            w.writerow([it["session_name"], it["idx"], it["condition"],
                        it["text"].replace(">", " ").replace("~", "."),
                        d.replace(">", " ").replace("~", "."), int(c[0]), int(c[1])])
    print(f"TEST ({len(test)} sentences, best epoch {best_epoch}): "
          f"CER {100 * res['cer']:.2f}% [{100 * res['cer_ci'][0]:.2f}, {100 * res['cer_ci'][1]:.2f}]  "
          f"WER {100 * res['wer']:.2f}% [{100 * res['wer_ci'][0]:.2f}, {100 * res['wer_ci'][1]:.2f}]")


# ---------------------------------------------------------------- run bookkeeping
def aug_scale(epoch, args):
    """Factor on both noise SDs: 0 for epochs <= HOLD, linear to 1 at epoch END, then 1 (1 if --noise_warmup
    is off). Like the lr, it depends only on the epoch number, so resuming needs no extra state."""
    if args.noise_warmup is None:
        return 1.0
    hold, end = args.noise_warmup
    return min(1.0, max(0.0, (epoch - hold) / (end - hold)))


def cosine_lr(epoch, args):
    """Learning rate for epoch 1..max_epochs: half a cosine wave from lr down to lr_min.
    It depends only on the epoch number, so a resumed run needs no extra saved state."""
    progress = (epoch - 1) / max(args.max_epochs - 1, 1)         # 0 at the first epoch, 1 at the last
    return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * progress))



def git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        path = os.path.join(here, "COMMIT")          # written when code is copied to the cluster
        return open(path).read().strip() if os.path.exists(path) else "unknown"


def save_atomic(obj, path):
    """Write to a temporary file, then rename: a job killed mid-save never leaves a broken file."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def trim_log(log_path, last_epoch):
    """After resuming, drop log rows for epochs that weren't saved in last.pt."""
    with open(log_path) as f:
        rows = list(csv.reader(f))
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if int(r[0]) <= last_epoch])


# ---------------------------------------------------------------- main
def main():
    sys.stdout.reconfigure(line_buffering=True)    # show each line in Slurm logs right away
    args = parse_args()
    assert args.noise_warmup is None or args.noise_warmup[0] < args.noise_warmup[1], "--noise_warmup needs HOLD < END"
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    last_path, best_path = os.path.join(run_dir, "last.pt"), os.path.join(run_dir, "best.pt")
    log_path = os.path.join(run_dir, "log.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # a run name belongs to one configuration: refuse to resume with different settings
    config_path = os.path.join(run_dir, "config.json")
    if os.path.exists(config_path):
        old = json.load(open(config_path))["args"]
        diff = {k: (old.get(k), v) for k, v in vars(args).items()
                if k != "patience" and old.get(k) != v}         # max_epochs sets the lr schedule
        if diff:
            raise SystemExit(f"{run_dir} exists with different settings {diff}; use a new --run_name")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train, val, test, char_map, n_sessions = load_data(args)
    model = Decoder(n_sessions, hidden=args.hidden, encoder=args.encoder, input_layer=args.input_layer,
                    smooth_sd_bins=args.smooth_ms / args.bin_ms).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    use_aug = not (args.no_aug or args.overfit)
    print(f"device {device}; {count_parameters(model):,} parameters; "
          f"train {len(train)}, val {len(val)}, test {len(test)} sentences; augmentation {use_aug}")

    epoch, best_cer, best_epoch, bad_epochs, finished = 0, float("inf"), 0, 0, False
    if os.path.exists(last_path):
        state = torch.load(last_path, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, best_cer, best_epoch = state["epoch"], state["best_cer"], state["best_epoch"]
        bad_epochs, finished = state["bad_epochs"], state["finished"]
        torch.set_rng_state(state["rng_cpu"])
        if device.type == "cuda" and state["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        trim_log(log_path, epoch)
        print(f"Resumed from epoch {epoch} (best val CER {100 * best_cer:.2f}% at epoch {best_epoch})")
    else:
        with open(config_path, "w") as f:
            json.dump({"args": vars(args), "git_commit": git_commit(), "device": str(device),
                       "torch": torch.__version__, "n_parameters": count_parameters(model),
                       "n_train": len(train), "n_val": len(val), "n_test": len(test),
                       "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
                       "val_fraction": VAL_FRACTION, "val_seed": VAL_SEED}, f, indent=2)
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr"] + (["aug_scale"] if args.noise_warmup else [])
                                   + ["train_loss", "val_loss", "val_cer", "val_wer", "seconds"])

    while not finished:
        epoch += 1
        t0 = time.time()
        lr = cosine_lr(epoch, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        scale = aug_scale(epoch, args)
        model.train()
        losses, skipped = [], 0
        for idx in make_batches(train, shuffle=True):
            x, lengths, y, y_lengths, session = collate(train, idx, device)
            if use_aug:
                x = augment(x, lengths, scale * args.noise_sd, scale * args.offset_sd)   # noise, then smoothing
            log_probs = model(x, session)                                    # (B, T, 32)
            loss = ctc(log_probs.transpose(0, 1), y, lengths, y_lengths)     # CTC wants (T, B, 32)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            if torch.isfinite(grad_norm):           # one NaN/inf gradient would make every weight NaN for good,
                optimizer.step()                    # so skip that batch's update (and count it) instead
                losses.append(loss.item())
            else:
                skipped += 1

        decoded, val_loss = decode_all(model, val, char_map, ctc, device)
        res = score([it["text"] for it in val], decoded)
        seconds = time.time() - t0

        if res["cer"] < best_cer:
            best_cer, best_epoch, bad_epochs = res["cer"], epoch, 0
            save_atomic({"model": model.state_dict(), "epoch": epoch, "val_cer": best_cer}, best_path)
        else:
            bad_epochs += 1
        finished = bad_epochs >= args.patience or epoch >= args.max_epochs
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                     "best_cer": best_cer, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                     "finished": finished, "rng_cpu": torch.get_rng_state(),
                     "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
                    last_path)
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{lr:.3g}"] + ([f"{scale:.3f}"] if args.noise_warmup else [])
                                   + [f"{np.mean(losses):.4f}", f"{val_loss:.4f}",
                                    f"{res['cer']:.4f}", f"{res['wer']:.4f}", f"{seconds:.1f}"])
        print(f"epoch {epoch:3d}  lr {lr:.2e}" + (f"  noise x{scale:.2f}" if args.noise_warmup else "")
              + f"  train loss {np.mean(losses):.3f}  val loss {val_loss:.3f}  "
              f"val CER {100 * res['cer']:.2f}%  WER {100 * res['wer']:.2f}%  {seconds:.1f}s"
              + ("  *" if best_epoch == epoch else "")
              + (f"  ({skipped} batches skipped: non-finite gradient)" if skipped else ""))
        if epoch == 1 or epoch % SHOW_EVERY == 0 or finished:
            show_examples(val, decoded)

    print(f"Finished at epoch {epoch}; best val CER {100 * best_cer:.2f}% at epoch {best_epoch}")
    if test and not os.path.exists(os.path.join(run_dir, "test_metrics.json")):
        model.load_state_dict(torch.load(best_path)["model"])
        evaluate_test(model, test, char_map, ctc, device, run_dir, best_epoch, best_cer)


if __name__ == "__main__":
    main()
