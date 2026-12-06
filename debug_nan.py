"""One-off debugging of the non-finite gradients seen in some training runs.

Loads a run's last.pt (model, optimizer, RNG states) and replays its next training batches exactly as
train.py does (augmentation, clipping, AdamW step, skip on a non-finite gradient). For every batch it
records the gradient norm before clipping. For the first few bad batches it reports:
  - whether the loss itself (and each sentence's loss) is finite
  - whether the gradient of the loss w.r.t. the log-probabilities is finite (CTC backward) or only the
    parameter gradients are not (backward through the GRU)
  - which parameters have non-finite gradients
  - the same batch again with: the same settings (reproducible?), cut to its first --cut steps (targets cut
    in proportion), each sentence alone, CTC in float64, cuDNN TF32 off, cuDNN off

Usage:  python debug_nan.py --run runs/shared-blocks-s0-c600 [--n_batches 120] [--cut 500]
"""
import argparse
import json

import torch
import torch.nn as nn

import train
from model import Decoder


def grads_of(model, x, lengths, y, y_lengths, session, ctc, double=False, seed=0):
    """Forward + backward on one batch with a fixed dropout seed. Returns a summary dict."""
    model.zero_grad()
    torch.manual_seed(seed)
    log_probs = model(x, session)
    log_probs.retain_grad()
    lp = log_probs.double() if double else log_probs
    per_sentence = nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)(
        lp.transpose(0, 1), y, lengths, y_lengths).detach()
    loss = ctc(lp.transpose(0, 1), y, lengths, y_lengths)
    loss.backward()
    bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    per_param = {n: p.grad.double().norm().item() for n, p in model.named_parameters() if p.grad is not None}
    norm = torch.tensor(sum(v ** 2 for v in per_param.values()) ** 0.5)     # float64: no overflow
    top = sorted(per_param.items(), key=lambda kv: -kv[1] if kv[1] == kv[1] else float("-inf"))[:3]
    return {"loss": loss.item(), "loss_finite": bool(torch.isfinite(loss)),
            "sentence_losses_finite": int(torch.isfinite(per_sentence).sum()), "n": len(per_sentence),
            "logprob_grad_finite": bool(torch.isfinite(log_probs.grad).all()),
            "logprob_min": log_probs.min().item(),
            "grad_norm": norm.item(), "bad_params": bad,
            "top": ", ".join(f"{n} {v:.2g}" for n, v in top)}


def show(label, r):
    print(f"    {label:28s} loss {r['loss']:9.4f} finite={r['loss_finite']}  sentence losses finite "
          f"{r['sentence_losses_finite']}/{r['n']}  d(loss)/d(logprobs) finite={r['logprob_grad_finite']}  "
          f"grad norm {r['grad_norm']:.3g}  min logprob {r['logprob_min']:.1f}  "
          f"non-finite grads: {r['bad_params'] if r['bad_params'] else 'none'}\n"
          f"    {'':28s} largest parameter gradients: {r['top']}")


def cut_batch(x, lengths, y, y_lengths, cut):
    """Keep the first `cut` steps of each sentence and the same fraction of its characters (at least 1)."""
    ys, new_len, new_ylen, start = [], [], [], 0
    for T, L in zip(lengths.tolist(), y_lengths.tolist()):
        keep = max(1, round(L * min(1.0, cut / T)))
        ys.append(y[start:start + keep]); start += L
        new_len.append(min(T, cut)); new_ylen.append(keep)
    dev = x.device
    return (x[:, :cut].contiguous(), torch.tensor(new_len, device=dev), torch.cat(ys),
            torch.tensor(new_ylen, device=dev))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", default="data/processed/hwbci.pt")
    p.add_argument("--n_batches", type=int, default=120)
    p.add_argument("--n_bad", type=int, default=3, help="analyse this many bad batches, then stop")
    p.add_argument("--cut", type=int, default=500)
    p.add_argument("--bad_norm", type=float, default=float("inf"),
                   help="also analyse batches whose gradient norm before clipping exceeds this")
    a = p.parse_args()

    cfg = argparse.Namespace(**json.load(open(f"{a.run}/config.json"))["args"])
    cfg.data = a.data
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}; torch {torch.__version__}; cudnn.allow_tf32 {torch.backends.cudnn.allow_tf32}; "
          f"matmul.allow_tf32 {torch.backends.cuda.matmul.allow_tf32}")
    trn, _, _, _, n_sessions = train.load_data(cfg)
    model = Decoder(n_sessions, hidden=cfg.hidden, encoder=cfg.encoder, input_layer=cfg.input_layer,
                    smooth_sd_bins=cfg.smooth_ms / cfg.bin_ms).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=train.WEIGHT_DECAY)
    state = torch.load(f"{a.run}/last.pt", weights_only=False)
    model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng_cpu"])
    if device.type == "cuda" and state["rng_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    epoch = state["epoch"]
    print(f"loaded {a.run} at epoch {epoch}; replaying the next {a.n_batches} training batches")
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    norms, n_bad, b = [], 0, 0
    model.train()
    while b < a.n_batches and n_bad < a.n_bad:
        epoch += 1
        lr = train.cosine_lr(epoch, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        for idx in train.make_batches(trn, shuffle=True):
            if b >= a.n_batches or n_bad >= a.n_bad:
                break
            b += 1
            x, lengths, y, y_lengths, session = train.collate(trn, idx, device)
            x = train.augment(x, lengths, cfg.noise_sd, cfg.offset_sd)
            log_probs = model(x, session)
            loss = ctc(log_probs.transpose(0, 1), y, lengths, y_lengths)
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), train.GRAD_CLIP)
            norms.append(norm.item())
            if torch.isfinite(norm):
                opt.step()
            if torch.isfinite(norm) and norm.item() <= a.bad_norm:
                continue
            n_bad += 1
            print(f"\nBAD batch {b} (epoch {epoch}): grad norm {norm.item():.3g}, loss {loss.item():.4f}; {len(idx)} sentences, "
                  f"steps {int(lengths.min())}-{int(lengths.max())}, characters {int(y_lengths.min())}-{int(y_lengths.max())}")
            rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if device.type == "cuda" else None)
            print("  grad norm before clipping, previous 10 batches: "
                  + ", ".join(f"{v:.3g}" for v in norms[-11:-1]))
            show("same batch, dropout seed 0", grads_of(model, x, lengths, y, y_lengths, session, ctc))
            show("repeat (same dropout seed)", grads_of(model, x, lengths, y, y_lengths, session, ctc))
            show(f"first {a.cut} steps only", grads_of(model, *cut_batch(x, lengths, y, y_lengths, a.cut), session, ctc))
            show("CTC in float64", grads_of(model, x, lengths, y, y_lengths, session, ctc, double=True))
            torch.backends.cudnn.allow_tf32 = False
            show("cuDNN TF32 off", grads_of(model, x, lengths, y, y_lengths, session, ctc))
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.enabled = False
            show("cuDNN off", grads_of(model, x, lengths, y, y_lengths, session, ctc))
            torch.backends.cudnn.enabled = True
            # (no 'eval mode' test: cuDNN GRU backward only runs in training mode)
            print("  each sentence alone (as in training):")
            for k in range(len(idx)):
                L0 = int(y_lengths[:k].sum()); L = int(y_lengths[k])
                r = grads_of(model, x[k:k + 1, :int(lengths[k])], lengths[k:k + 1], y[L0:L0 + L],
                             y_lengths[k:k + 1], session[k:k + 1], ctc)
                if r["bad_params"] or not r["loss_finite"] or r["grad_norm"] > a.bad_norm:
                    show(f"sentence {k} (T {int(lengths[k])}, L {L})", r)
            opt.zero_grad()
            torch.set_rng_state(rng[0])                  # the tests reseed; restore the training RNG
            if rng[1] is not None:
                torch.cuda.set_rng_state_all(rng[1])
    finite = [v for v in norms if v == v and v != float("inf")]
    print(f"\n{b} batches replayed, {sum(1 for v in norms if not (v == v and v != float('inf')))} non-finite; "
          f"finite grad norms: median {sorted(finite)[len(finite) // 2]:.3g}, max {max(finite):.3g}; "
          f"> 1e3: {sum(v > 1e3 for v in finite)}, > 1e6: {sum(v > 1e6 for v in finite)}"
          if finite else f"\n{b} batches replayed, all non-finite")


if __name__ == "__main__":
    main()
