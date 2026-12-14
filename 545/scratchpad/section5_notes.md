# Section 5 (Model): talking points per cell

Code is in `section5_cells.py` (one `# %% [CELL n]` block per notebook code cell). Paste order: CELLs 1-3 into 5.1, CELLs 4-5 into 5.2. Check with `CELLS=section5_cells.py python3 -I scratchpad/run_section4.py` from `545/` (about 3 minutes, most of it the feature extraction in section 4).

**Depends on earlier sections:** `torch`, `device`, `V` (62), `train_loader` and the collate dict from 4.3 (`x`, `in_lengths`, `frame_ids`).

What the paper specifies (Graves et al. 2006, section 5.2), for reference:

| Item | Paper | Here |
|---|---|---|
| Architecture | BLSTM, peepholes and forget gates | `nn.LSTM`, bidirectional: forget gates yes, peepholes no |
| Hidden size | 100 blocks per direction | 100 per direction |
| Input / output | 26 in, 62 out (61 phones + blank) | same |
| Weights | 114,662 | 114,862 |
| Init | uniform in [-0.1, 0.1] | same, applied to every parameter |
| Input noise | Gaussian, std 0.6 (CTC) | same, training only |
| Optimiser | online SGD (update after every example), lr 1e-4, momentum 0.9 | Section 6 |

---

## 5.1 biLSTM

**Cell 1: the model**
- One recurrent layer, read in both directions: a forward LSTM (left to right) and a backward LSTM (right to left), 100 blocks each. At every frame the output layer sees both, 200 numbers, so each frame's prediction uses the past *and* the future of the utterance. A phone's identity depends on its neighbours, which is why this is a good fit
- Output layer: 200 -> 62 logits per frame (blank + 61 phones). Softmax comes later, in the loss
- Parameter count 114,862 vs the paper's 114,662. The 200 difference is bookkeeping: PyTorch's LSTM has two bias vectors per gate and no peepholes, Graves' has one bias vector and three peephole weights per block. Per direction that is +400 vs +300, so +100 each way. Everything else (weights 2 x 4 x 100 x (26 + 100) and the output layer 200 x 62 + 62) is identical
- Peepholes are connections from the cell's memory straight into its gates. PyTorch has no built-in support. A custom cell would work but be much slower; worth a sentence as a known difference
- Init: PyTorch's default for an LSTM with 100 hidden units is already uniform +-0.1 (it is 1/sqrt(hidden)), but the output layer's default is not, so every parameter is set explicitly
- Input noise (std 0.6) is added to the z-scored features during training only. It acts as a regulariser, and the paper found it mattered more for CTC than for the baseline
- `pack_padded_sequence`: batches are padded, and the backward LSTM starts at the *end*. Without the lengths it would start in a run of padding. Packing makes each utterance behave as if it were alone
- States start at zero for every utterance (the paper: "network activations were reset to 0 at the start of each example")

**Cell 2: one batch through**
- Shapes: `(B, T, 26)` in, `(B, T, 62)` out. CTC wants `(T, B, V)` log-probabilities, so `log_softmax` then `permute(1, 0, 2)`. This is the permute promised at the end of 4.3
- Sanity: probabilities sum to 1 at every frame
- Untrained, so the numbers mean nothing yet

**Cell 3: padding doesn't leak (optional)**
- The same utterance, alone and inside a batch padded to 1,373 frames, gives the same output (max difference 2e-07, float rounding). This is the check that packing works. Skip it if it reads as a smoke test

## 5.2 Cross-Entropy Baseline (Control)

**Cell 4: baseline model + loss**
- Same network and same input features, one change: the target. CTC is told only the phone *sequence*. The baseline is told the phone at *every frame* (`frame_ids` from 4.3), so it needs the segmentation that CTC does without. That is the comparison in 8.3
- Paper's comparison network: 61 outputs (no blank, since every frame is a phone), input noise 0.5 and a lower learning rate (1e-5 vs 1e-4), "set for the two systems independently, following a rough search". Weights: 114,461 in the paper, 114,661 here (same 200 bookkeeping difference)
- Note this is not the paper's hybrid exactly: theirs puts an HMM on top and trains against Viterbi forced alignments. Here the frame labels come straight from TIMIT's hand segmentation, and the baseline stands on its own
- `ce_loss`: our ids are 1..61 (0 is blank), the 61-way output wants 0..60, so subtract 1. Padding stays `-100` and is ignored

**Cell 5: starting loss**
- An untrained network is close to guessing uniformly, so the loss should start near ln 61 = 4.11. It does (4.12). If it started far from that, something is wrong

---

## Things for Section 6 (not decided here)
- The paper updates the weights after every single example (batch size 1) with momentum 0.9. Our loader uses batches of 16 (4.3). Batch 1 is slower per epoch but closer to the paper; this is a choice to make and state
- Learning rates: 1e-4 for CTC, 1e-5 for the baseline
- Early stopping on the 184-utterance validation set (4.1)
