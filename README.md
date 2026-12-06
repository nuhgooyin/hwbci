# Decoding attempted handwriting from motor-cortex activity with a GRU and CTC

We decode text from the neural activity of a person who attempts to write by hand, using the
public dataset of Willett et al. (2021). Our model is a **per-session linear input layer followed by a two-layer GRU
trained with connectionist temporal classification (CTC)**: it reads 192 channels of spike counts and outputs a
sequence of characters, without a language model and without character-level timing labels. We evaluate it on the
dataset's two official train/test splits with character and word error rates (CER, WER).

Every choice was made on validation sentences. The test results were read once, after training and all choices
were finished; each run was evaluated with its best-validation checkpoint. The one exception is an early pilot run on
HeldOutBlocks, whose test CER (16.7%, against 8.4% on validation) was seen before the final settings were chosen. It
is not part of the results.

## Contents

- [Model](#model)
- [Data](#data)
- [Training](#training)
- [Results](#results)
- [Ethical considerations](#ethical-considerations)
- [Reproducing the results](#reproducing-the-results)

## Model

![Architecture](figures/architecture.png)

For one sentence the input is a matrix of spike counts, 192 electrodes × T time steps of 20 ms. The forward pass:

1. **Training noise** (training only): white Gaussian noise with SD 0.6 on every value, plus one constant offset per
   electrode and sentence with SD 0.3, which mimics slow drift in the recordings. Padding stays zero. The noise is
   off for the first 50 epochs and ramps up linearly to full strength at epoch 100 (warm-up).
2. **Gaussian smoothing** over time (fixed, not learned): SD 40 ms, 9 taps (±80 ms), the same for every electrode,
   as in the original code. This is the only part of the model that looks ahead in time (80 ms).
3. **Session layer**: a `Linear(192, 192)` for each of the 10 recording sessions, initialized to the identity. It
   corrects session-to-session changes in the recordings before the shared layers.
4. **Two-layer GRU** with 512 units per layer and dropout 0.3 between the two layers. It runs forward in time only.
5. **Output layer**: `Linear(512, 32)` and log-softmax over 31 characters (26 letters, space, comma, apostrophe,
   period, question mark) plus the CTC blank.
6. **CTC**: during training, the CTC loss between the per-step log-probabilities and the target text; at test time,
   best-path decoding (most likely class at each step, merge repeats, drop blanks).

**Parameters: 3,047,328**, all learned:

| Part | Shape | Parameters |
|---|---|---|
| Session layers | 10 × (192 × 192 weights + 192 biases) | 370,560 |
| GRU layer 1 | 3 gates × (512 × 192 input + 512 × 512 recurrent weights + 2 × 512 biases) | 1,084,416 |
| GRU layer 2 | 3 gates × (512 × 512 input + 512 × 512 recurrent weights + 2 × 512 biases) | 1,575,936 |
| Output layer | 512 × 32 weights + 32 biases | 16,416 |

Comparisons: a **shared input layer** (one `Linear(192, 192)` for all sessions; 2,713,824 parameters) and an **MLP
baseline** without memory (same smoothing and session layers, then `Linear(192, 512)`–ReLU–Dropout(0.3)–
`Linear(512, 512)`–ReLU–Dropout(0.3)–`Linear(512, 32)` applied to each time step on its own; 748,448 parameters).

Code: [`model.py`](model.py).

### Examples

From the final model (the seed with the lowest validation CER on each split):

| | Sentence | CER |
|---|---|---|
| **Correct** (HeldOutTrials, session 2020-01-08) | true: `already the grass was becoming crisp with frost.`<br>decoded: `already the grass was becoming crisp with frost.` | 0% |
| **Failure** (HeldOutBlocks, session 2020-01-06) | true: `and she marched off without looking back.`<br>decoded: `a she manehed off utheut lookcning bekcu..` | 31.7% |

The failure is the worst of the 228 HeldOutBlocks test sentences; the most frequent errors are confusions between
letters with similar pen strokes (r/n, e/a, k/l).

## Data

**Source.** Willett, Avansino, Hochberg, Henderson & Shenoy (2021), "High-performance brain-to-text communication
via handwriting", *Nature* 593, 249–254. Data: Dryad, doi:[10.5061/dryad.wh70rxwmv](https://doi.org/10.5061/dryad.wh70rxwmv).
The data are not in this repository; download `handwritingBCIData.tar.gz` (about 1.4 GB) from Dryad.

One participant (T5, BrainGate2 pilot clinical trial) with two 96-electrode arrays in the hand area of motor cortex
attempted to handwrite sentences shown on a screen. The dataset gives the number of threshold crossings
("spikes") per electrode in 10 ms bins.

**Summary statistics** (10 sessions with sentences, 2019-05-08 to 2020-01-15):

| | |
|---|---|
| Sentences | 1,000, of which 33 are marked as excluded → **967 usable** |
| Characters (usable sentences) | 42,267; mean 43.7 per sentence (range 3–117); mean 8.2 words |
| Duration | mean 39.2 s per sentence (range 3.2–138.8 s), 632 min in total |
| Writing speed | about 67 characters per minute |
| Input | 192 electrodes; 10 ms bins in the files, 20 ms in our model |

![Sentence durations](figures/sentence_lengths.png)

730 sentences are in the official splits (mean 52.8 characters, 9.9 words, 46.8 s); the short copy-from-memory
phrases (3.2–24.1 s) are in neither split.

**Transformations** ([`prepare_data.py`](prepare_data.py), following the original code's `dataPreprocessing.py`):

- Each sentence runs from the go cue to the end of the sentence (`numTimeBinsPerSentence` bins).
- Per electrode, subtract the mean of the single-letter block of the same session that is nearest in block number
  (ties go to the earlier block), then divide by the electrode's standard deviation over all single-letter data
  (`stdAcrossAllData`). Only neural data, never labels, is used for these statistics.
- Average each pair of 10 ms bins into one 20 ms bin (a final odd bin is dropped).
- Targets: each character becomes an index 1–31; 0 is the CTC blank.
- Sentences in a batch are zero-padded at the end; their true lengths are passed to the CTC loss.

**Augmentation** (training only): white noise SD 0.6 on every value and one offset per electrode and sentence with
SD 0.3, added before the smoothing; off until epoch 50, then ramped up linearly to full strength at epoch 100 (see
[Training](#training) for why these values).

**Splits.** We use the dataset's two official splits exactly as given:

| Split | What is held out | Train | Test |
|---|---|---|---|
| HeldOutTrials | a few random sentences of every session | 574 | 63 |
| HeldOutBlocks | whole blocks: train on all open-loop copying, test on all closed-loop copying | 502 | 228 |

Copy-from-memory and free-writing sentences are in neither split. For validation we hold out a random 10% of each
session's training sentences (57 for HeldOutTrials, 51 for HeldOutBlocks), with a fixed seed, so every run uses the
same validation sentences. The test sentences are used once per run, at the end.

## Training

[`train.py`](train.py): AdamW (learning rate 1e-3, weight decay 1e-2), batches of 16 whole sentences, gradient
clipping at norm 1, 600 epochs, learning rate decaying along a cosine curve to 1e-5. Batches group sentences of
similar length (lengths jittered by ±20% each epoch, so batch contents change) and are visited in a new random order
every epoch. A batch whose gradient norm is not finite is skipped. We keep the checkpoint with the lowest validation
CER and evaluate it on the test set once. One run takes about 50–60 minutes on an NVIDIA L40S GPU; the whole project used 59.3 GPU-hours (117 Slurm jobs,
including tests and failed runs).

Training curve of the final model (the final-recipe run with the lowest validation CER on each split):

![Training curve](figures/training_curve.png)

**How the hyperparameters were chosen.** The architecture (GRU size, dropout, input layer) and the optimizer
settings come from the project proposal and were not tuned. All choices below were made on validation CER only:

- A first batch with early stopping (patience 30 epochs) stopped most runs while CTC still output only blanks, so we
  train for a fixed 600 epochs and keep the best-validation checkpoint instead.
- With the original code's noise level (white SD 1.2, offset SD 0.6), most runs never left a plateau at about 72%
  validation CER, where the model writes common sentence openings followed by repeated vowels. A diagnostic batch
  (seed 0) varied the noise level (none, half, full) and the time step (20, 40, 80 ms). Half noise at 20 ms was the
  only setting that left the plateau on both splits, so we kept 20 ms and half noise.
- With more seeds, constant half noise still stayed on the plateau in 3 of 8 runs (all on HeldOutTrials), while
  every per-session GRU run that started without noise escaped within 10–14 epochs (6 of 6 with no noise at all, 12 of 12 with a
  noise warm-up). Training without noise validates worse (7–8% CER) than with half noise (3–5%), so the final
  recipe trains the first 50 epochs without noise and then ramps half noise in linearly until epoch 100. With the
  same warm-up, full noise also escaped in every run but validated worse than half noise (about 5% vs 3%).
- A lower learning rate (3e-4, full noise, one seed) did not leave the plateau either.
- Gradients occasionally explode when back-propagating through the longest sentences (several thousand steps);
  skipping those rare batches keeps a run from turning into NaN.

A run counts as having **escaped** the plateau if its best validation CER is below 40%. Runs that never escape are
reported as such, not rerun.

**Noise settings** (20 ms bins, seeds 0–2, plus seeds 3–4 for constant half noise on HeldOutTrials). Best validation
CER in %, mean ± std over the runs that escaped; † no run escaped, mean ± std over all runs:

| Training noise (white SD / offset SD) | HeldOutTrials escaped | val CER | HeldOutBlocks escaped | val CER |
|---|---|---|---|---|
| None | 3 of 3 | 7.61 ± 0.33 | 3 of 3 | 7.55 ± 0.56 |
| Constant half (0.6 / 0.3) | 2 of 5 | 4.26 ± 1.33 | 3 of 3 | 3.07 ± 0.30 |
| Constant full (1.2 / 0.6, the original code's level) | 1 of 3 * | 5.33 (one run) | 0 of 3 | 72.31 ± 0.62 † |
| **Half + warm-up (final model)** | 3 of 3 | **3.32 ± 0.26** | 3 of 3 | **2.83 ± 0.10** |
| Full + warm-up | 3 of 3 | 5.34 ± 0.26 | 3 of 3 | 5.04 ± 0.20 |

\* Seeds 1 and 2 of this row had turned into NaN (at epochs 13 and 22) before batches with non-finite gradients were
skipped; both were restarted from scratch with the same seeds. Seed 1 is the run that escaped.

**Bin size and learning rate** (one run each, seed 0, constant noise, no warm-up; best validation CER in %,
"stuck" = never below 40%). At 40 and 80 ms the white-noise SD was scaled down for the coarser bins (full: 0.86 and
0.58; half: 0.43 and 0.29); the offset SD is as at 20 ms.

| Setting | HeldOutTrials | HeldOutBlocks |
|---|---|---|
| 20 ms, half noise | 3.32 | 2.76 |
| 20 ms, full noise | 73.75 (stuck) | 73.01 (stuck) |
| 40 ms, half noise | 71.68 (stuck) | 2.60 |
| 40 ms, full noise | 70.30 (stuck) | 72.38 (stuck) |
| 80 ms, half noise | 70.79 (stuck) | 3.07 |
| 80 ms, full noise | 71.38 (stuck) | 72.38 (stuck) |
| 20 ms, full noise, learning rate 3e-4 | – | 71.51 (stuck) |

Coarser bins did not help: full noise stayed stuck at every bin size, and only 20 ms with half noise escaped on both
splits. Validation CER of the seed-2 runs in the five noise settings (dotted lines: epochs 50
and 100, the start and end of the warm-up):

![Validation curves](figures/val_curves.png)

## Results

**Metrics.** Character error rate (CER) = edit distance between decoded and true characters, summed over all test
sentences and divided by the total number of true characters; word error rate (WER) likewise for words. We follow the
original evaluation code (`rnnEval.py`). Results are means ± standard deviations over the runs (seeds 0–2) that escaped
the plateau, with escaped k of N given separately (if no run of a model escaped, as for the MLP, the mean is over
all its runs and marked †); 95% confidence intervals per run come from bootstrap resampling of test sentences.

**Test results** (CER and WER in %):

| Model | HeldOutTrials CER | WER | escaped | HeldOutBlocks CER | WER | escaped |
|---|---|---|---|---|---|---|
| **Final model** (per-session layer, GRU, half noise + warm-up) | **3.16 ± 0.10** | **15.30 ± 0.79** | 3/3 | **9.25 ± 0.69** | **35.67 ± 2.35** | 3/3 |
| Full noise + warm-up | 5.35 ± 0.16 | 24.49 ± 1.29 | 3/3 | 8.97 ± 0.87 | 34.31 ± 3.60 | 3/3 |
| Shared input layer (half + warm-up) | 4.09 ± 0.39 | 19.95 ± 1.61 | 3/3 | 8.00 ± 0.08 | 30.90 ± 0.73 | 3/3 |
| MLP, no memory (half + warm-up) ‡ | 48.59 ± 0.52 † | 94.09 ± 0.95 † | 0/3 | 73.52 ± 1.30 † | 99.36 ± 0.12 † | 0/3 |
| No augmentation | 7.47 ± 0.54 | 32.58 ± 2.29 | 3/3 | 36.65 ± 4.00 | 79.41 ± 2.55 | 3/3 |
| *Original decoder, offline, raw output* (a) | *2.78* | *12.88* | – | *5.32* | *23.28* | – |
| *Original real-time decoder* (b) | – | – | – | *7.64* | *31.07* | – |

† No run escaped the plateau: mean ± std over all runs.
‡ The MLP's best-validation checkpoints are at epochs 67–77, during the warm-up (noise at 34–54% of its final
strength); its validation CER rises again once the noise reaches full strength (62–70% at epoch 600).
(a) Not our model; no language model. Trained with HMM-inferred character labels at every time step and with
synthetic sentences. "Raw" rows of the results table in the [reference code's README](https://github.com/fwillett/handwritingBCI).
(b) Not our model; no language model. The output stored with the dataset, scored by us with `metrics.py`;
HeldOutBlocks only, where every test sentence was written with this decoder running.

What the table shows:

- **HeldOutTrials** (test sentences from the same blocks as training sentences): the final model reaches 3.16% CER,
  close to the original decoder's offline raw output (2.78%, 95% interval 2.20–3.41%), which needed character
  timing labels and synthetic training sentences that we do not use.
- **HeldOutBlocks** (test blocks recorded later, in closed loop): 9.25% CER, worse than both original decoders.
  Validation CER (2.83%) did not predict this: our validation sentences come from the open-loop training blocks,
  so they do not measure the change to the later closed-loop blocks. Errors are highest in session 2020-01-06
  (15.5% CER for the final-model run analysed below; 6.9–9.9% in the other six).
- **The final model was chosen on validation; two variants score better on the HeldOutBlocks test.** The shared
  input layer reaches 8.00 ± 0.08% and full noise + warm-up 8.97 ± 0.87% (within one standard deviation of the
  final model's 9.25 ± 0.69%). The final model had a lower validation CER than both on both splits (HeldOutBlocks: 2.83%,
  vs 3.78% and 5.04%) and is best on the HeldOutTrials test; we changed nothing after seeing the test results.
- **Training noise gives robustness to the change between the training blocks and the later closed-loop test
  blocks**: the recordings drift over the day, and in closed loop the participant sees the decoder's output while
  writing. Without noise, HeldOutTrials is still 7.47%, but HeldOutBlocks collapses to 36.65%.
- **Memory over time matters**: the MLP, which sees one 20 ms step at a time (plus the ±80 ms smoothing), never
  gets below about 48% CER.
- **Error types** (final-model run with the lowest validation CER on HeldOutBlocks, seed 0): 1,061 character errors
  in 11,290 characters: 60% substitutions, 27% deletions, 13% insertions. The most frequent confusions are r→n (70),
  e→a (31), n→r (27), e→o (26) and k→l (20): letters with similar pen trajectories.

Training curve of the final model: see [Training](#training).

**Why the performance is reasonable for this problem.** Chance level is near 100% CER, a model that ignores
the neural input and writes common sentence openings scores about 72% (the plateau where failed runs stay), and the
MLP baseline, which decodes each moment on its own, stays near 50–75%. Our decoder outputs characters with best-path decoding and no
language model, so every spelling mistake counts; the original study's best results (0.34% / 0.90% CER) add a
language model on top of the raw outputs we compare against. It learns from about 500 sentences of a single
participant (fewer after holding out validation sentences), with only sentence-level text as targets, while the
original decoder was trained with character timing labels from an HMM and with synthetic sentences. On
HeldOutTrials it comes within 0.4 percentage points of that decoder's raw output. HeldOutBlocks is the harder test,
since its test blocks were recorded later and in closed loop; there it is about 1.6 points behind the original
real-time decoder and 3.9 points behind its offline raw output. We see two reasons for the remaining gap on
HeldOutBlocks. The original pipeline builds synthetic sentences from single-character snippets, which makes its
training data far more varied and which we cannot do without character labels. And our validation sentences come
from the training blocks, so they could not choose settings for robustness to later blocks.

## Ethical considerations

- **Consent and privacy.** The data come from one participant in a clinical trial (BrainGate2) with informed
  consent and institutional review board approval, and were released publicly by the study's authors; the
  participant is identified only as T5. Neural recordings are among the most personal data there
  are, and a decoder of intended writing could in principle reveal what someone means to say. Any use beyond
  research needs explicit consent for each purpose and control by the user over when decoding is active.
- **Errors carry meaning.** A wrong character can change what a person appears to say. A communication system
  built on such a decoder must show the user the decoded text and let them correct it before it is sent;
  error rates should be reported honestly, including runs that failed to train.
- **Generalization.** All results come from one person with tetraplegia, recorded over about eight months. They do not
  show that the method works for other people, other implants or over years; claims should be limited accordingly.
- **Access.** Intracortical BCIs require brain surgery and expensive equipment. Research such as this should not
  be presented as an available treatment, and future benefits should be weighed against the risks of surgery.

## Reproducing the results

```bash
# Python 3.11 with torch, numpy, scipy, matplotlib
uv venv .venv && source .venv/bin/activate && uv pip install torch numpy scipy matplotlib
# download handwritingBCIData.tar.gz from Dryad and extract it to data/raw/
python prepare_data.py                 # -> data/processed/hwbci.pt
python metrics.py                      # scoring sanity check on the original decoder's output
python train.py --split HeldOutBlocks --seed 0 --noise_sd 0.6 --offset_sd 0.3 --noise_warmup 50 100 \
    --run_name gru-20ms-half-wu-blocks-s0
python summarize.py                    # validation summary and figures
python summarize.py --with_test        # test tables (main-table runs only); run once, after all choices
```

The runs were made on the Alliance Killarney cluster (NVIDIA L40S GPUs) with the Slurm scripts in
[`slurm/`](slurm/) and the grid files in [`configs/`](configs/) (one line of `train.py` arguments per run). The scripts
load Python with `module load` and activate a virtual environment in `~/envs/hwbci`; the account and resources are
given on the command line. From the repository folder on the cluster:

```bash
mkdir -p slurm_logs
OPTS="--account=<your-account> --gpus-per-node=1 --mem=32G --cpus-per-task=4"
sbatch $OPTS slurm/train.sh --split HeldOutBlocks --seed 0 --noise_sd 0.6 --offset_sd 0.3 \
    --noise_warmup 50 100 --run_name gru-20ms-half-wu-blocks-s0        # one run
sbatch $OPTS --array=0-17 slurm/grid.sh configs/groups_fi.txt          # one run per line of a grid file
```

| File | Purpose |
|---|---|
| `inspect_data.py` | checks of the raw data (alignment, split indices) and summary statistics |
| `prepare_data.py` | normalization and conversion to one PyTorch file |
| `metrics.py` | best-path decoding, CER/WER as in the original code, bootstrap intervals |
| `model.py` | the decoder |
| `train.py` | training, validation, checkpointing, resuming, one test evaluation |
| `summarize.py` | tables and figures (test tables only with `--with_test`) |
| `plot_architecture.py` | the architecture figure |
| `plot_electrode_means.py`, `plot_sentence_lengths.py` | data figures (mean firing rate per electrode, sentence durations) |
| `debug_nan.py` | the analysis of the exploding gradients |
| `slurm/`, `configs/` | Slurm job scripts and the `train.py` arguments of every run |
