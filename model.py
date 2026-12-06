"""The decoder (architecture from the project proposal).

    x (B, T, 192), session (B,)
      -> Gaussian smoothing over time            fixed (not learned), SD 40 ms, as in the original code
      -> drift correction: u_t = W_s x_t + b_s   one Linear(192, 192) per session (or one shared)
      -> encoder: 2-layer GRU (512 units)        or a 2-layer MLP per time step (baseline)
      -> Linear(hidden, 32) -> log_softmax       31 characters + blank (index 0)
      -> (B, T, 32) log-probabilities for the CTC loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 32          # blank + 31 characters
N_ELECTRODES = 192


class GaussianSmoothing(nn.Module):
    """Blur each electrode over time with a fixed Gaussian kernel (gaussSmooth in the original
    charSeqRNN.py). Like the original, keep kernel taps above 1% and pad with zeros at both ends.
    At SD 40 ms the kernel spans +-80 ms, so each output step sees up to 80 ms of future input:
    the only non-causal part of the decoder."""
    def __init__(self, sd_bins):
        super().__init__()
        t = torch.arange(-int(4 * sd_bins), int(4 * sd_bins) + 1, dtype=torch.float)
        k = torch.exp(-t ** 2 / (2 * sd_bins ** 2))
        k = k / k.sum()
        k = k[k > 0.01]
        k = k / k.sum()
        self.half_width = (len(k) - 1) // 2        # 4 bins at SD 2 bins (20 ms bins)
        self.register_buffer("kernel", k, persistent=False)

    def forward(self, x):                           # x: (B, T, 192)
        # each time step becomes a weighted average of itself and its neighbours within
        # +-half_width steps (zeros beyond the ends), the same for every electrode
        T, h = x.shape[1], self.half_width
        padded = F.pad(x, (0, 0, h, h))             # add h zero time steps at the start and the end
        return sum(self.kernel[j] * padded[:, j:j + T] for j in range(len(self.kernel)))


class Decoder(nn.Module):
    def __init__(self, n_sessions, hidden=512, encoder="gru", input_layer="per_session", dropout=0.3,
                 smooth_sd_bins=0):
        super().__init__()
        self.encoder_type = encoder
        self.smooth = GaussianSmoothing(smooth_sd_bins) if smooth_sd_bins > 0 else None

        # Drift correction: one 192x192 linear layer per session (or one for all sessions).
        # Starts as the identity (W = I, b = 0), so at first the data passes through unchanged.
        n_layers = n_sessions if input_layer == "per_session" else 1
        self.drift = nn.ModuleList([nn.Linear(N_ELECTRODES, N_ELECTRODES) for _ in range(n_layers)])
        for layer in self.drift:
            nn.init.eye_(layer.weight)
            nn.init.zeros_(layer.bias)

        if encoder == "gru":
            # Causal (forward-only) GRU: the output at step t only depends on steps <= t.
            self.encoder = nn.GRU(N_ELECTRODES, hidden, num_layers=2, dropout=dropout, batch_first=True)
        elif encoder == "mlp":
            # Baseline: the same 2-layer network applied to each time step on its own (no memory).
            self.encoder = nn.Sequential(
                nn.Linear(N_ELECTRODES, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        else:
            raise ValueError(encoder)

        self.output = nn.Linear(hidden, N_CLASSES)

    def forward(self, x, session):
        """x: (B, T, 192) float, session: (B,) long. Returns log-probs (B, T, 32) in float32."""
        # 0. fixed smoothing over time (after any training noise, as in the original)
        if self.smooth is not None:
            x = self.smooth(x)

        # 1. drift correction: each sentence goes through its own session's layer
        u = torch.zeros_like(x)
        for s in session.unique().tolist():
            rows = session == s
            layer = self.drift[s] if len(self.drift) > 1 else self.drift[0]
            u[rows] = layer(x[rows])

        # 2. encoder: (B, T, 192) -> (B, T, hidden)
        if self.encoder_type == "gru":
            h, _ = self.encoder(u)          # h holds the top layer's hidden state at every time step
        else:
            h = self.encoder(u)

        # 3. per-step scores for blank + 31 characters, as log-probabilities (float32 for CTC)
        logits = self.output(h)
        return logits.float().log_softmax(dim=-1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
