# Section 5, code cells. One block per notebook code cell, split by the "# %% [CELL n]" markers.
# Paste order: CELLs 1-3 into 5.1 (biLSTM), CELLs 4-5 into 5.2 (cross-entropy baseline).
# Needs from earlier in the notebook: torch, device, V (62: blank + 61 phones), train_loader (collate dict with x, in_lengths, frame_ids).


# %% [CELL 1]  5.1  The biLSTM
# Graves et al. 2006: "extended BLSTM architecture with peepholes and forget gates, 100 blocks in each of the forward and backward
# hidden layers ... The input layer was size 26, the softmax output layer size 62 (61 phoneme categories plus the blank label)"
# "Gaussian noise was added to the inputs with a standard deviation of 0.6"   "weights were initialised ... in the range [-0.1, 0.1]"
class BiLSTM(torch.nn.Module):
    def __init__(self, n_in=26, n_hidden=100, n_out=V, input_noise=0.6):
        super().__init__()
        self.input_noise = input_noise
        self.lstm = torch.nn.LSTM(n_in, n_hidden, batch_first=True, bidirectional=True)   # forward + backward, 100 blocks each
        self.out  = torch.nn.Linear(2 * n_hidden, n_out)                                  # both directions feed the output layer
        for p in self.parameters():
            torch.nn.init.uniform_(p, -0.1, 0.1)

    def forward(self, x, lengths):
        """x (B, T, 26), lengths (B,)  ->  logits (B, T, n_out)"""
        if self.training and self.input_noise:
            x = x + self.input_noise * torch.randn_like(x)                                # noise on the inputs, training only
        packed = torch.nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)                                                          # states start at 0 for every utterance
        h, _ = torch.nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        return self.out(h)

ctc_model = BiLSTM().to(device)
n_params = sum(p.numel() for p in ctc_model.parameters())
print(ctc_model)
print(f"\nparameters: {n_params:,}   (Graves et al.: 114,662)")


# %% [CELL 2]  5.1  One batch through the network, and what CTC will want from it
batch = next(iter(train_loader))
x, in_lengths = batch['x'].to(device), batch['in_lengths']

ctc_model.eval()
with torch.no_grad():
    logits = ctc_model(x, in_lengths)                                  # (B, T, V)
    log_probs = logits.log_softmax(-1).permute(1, 0, 2)                # (T, B, V): what CTC takes

print("x         :", tuple(x.shape), "  (B, T, 26)")
print("logits    :", tuple(logits.shape), "  (B, T, V)")
print("log_probs :", tuple(log_probs.shape), "  (T, B, V)")
print("each frame's probabilities sum to 1:", torch.allclose(log_probs.exp().sum(-1), torch.ones(log_probs.shape[:2], device=device), atol=1e-5))


# %% [CELL 3]  5.1  Padding must not leak into the backward direction
# The backward LSTM starts at the END of each sequence. With padding, that "end" would be a run of zeros unless the
# lengths are passed in (that is what pack_padded_sequence is for). Check: one utterance alone vs. inside a padded batch.
i = int(in_lengths.argmin())
with torch.no_grad():
    alone  = ctc_model(x[i:i + 1, :in_lengths[i]], in_lengths[i:i + 1])[0]
    padded = ctc_model(x, in_lengths)[i, :in_lengths[i]]
print(f"utterance of {in_lengths[i].item()} frames in a batch padded to {x.shape[1]}: max |alone - padded| = {(alone - padded).abs().max().item():.1e}")


# %% [CELL 4]  5.2  The cross-entropy baseline: same network, one label per frame
# Graves et al.'s comparison network used "61 units instead of 62 (no blank label)", lower input noise (0.5) and a lower learning rate.
# Trained framewise on the .PHN labels: every frame has to be told which phone it is, so it needs the segmentation CTC does without.
ce_model = BiLSTM(n_out=V - 1, input_noise=0.5).to(device)             # outputs are phones 1..61 (no blank)
print(f"parameters: {sum(p.numel() for p in ce_model.parameters()):,}   (Graves et al. hybrid: 114,461)")

def ce_loss(logits, frame_ids):
    """logits (B, T, 61); frame_ids (B, T) with phone ids 1..61 and -100 on padding  ->  mean cross entropy over real frames"""
    target = torch.where(frame_ids >= 0, frame_ids - 1, frame_ids)     # shift ids to 0..60, leave the -100 padding alone
    return torch.nn.functional.cross_entropy(logits.transpose(1, 2), target, ignore_index=-100)


# %% [CELL 5]  5.2  One batch: the loss an untrained network starts at
ce_model.eval()
with torch.no_grad():
    ce_logits = ce_model(x, in_lengths)
    start_loss = ce_loss(ce_logits, batch['frame_ids'].to(device)).item()
print(f"cross entropy: {start_loss:.3f}   (guessing uniformly over 61 phones would give ln 61 = {torch.log(torch.tensor(61.)).item():.3f})")
