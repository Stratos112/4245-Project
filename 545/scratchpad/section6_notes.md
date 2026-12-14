# Section 6 (Training): talking points per cell

Code is in `section6_cells.py` (one `# %% [CELL n]` block per notebook code cell). Paste order: CELLs 1-3 into 6.1, CELLs 4-6 into 6.2. **These cells have not been run end to end**: training is meant to happen in your notebook (see "Where to run it").

**Depends on earlier sections:** `torch`, `device`, `time`, `Path`, `plt`, `CTC`, `train_ds`, `val_ds`, `collate`, `ctc_model`, `ce_model`, `ce_loss`, `feat_mean`, `feat_std`.

What I did check (about 12 minutes of CPU, nothing trained):
- Your `CTC` and PyTorch's `ctc_loss` give the same loss on a real batch (2169.749 both), and gradients agree: max difference 0.033 element-wise against a total gradient norm of 329. So training with yours (`USE_OWN_CTC = True`) works; it is about 4x slower per step
- Rough CPU step times (random tensors at real shapes): batch 16, PyTorch CTC 0.64 s/step, yours 2.6 s/step. 220 steps per epoch, so about 2.3 minutes (PyTorch) or 9 minutes (yours) per epoch on CPU, before validation
- The loss and the packing/permute plumbing from section 5 feed the loop without changes

---

## 6.1 Training Loop

**Cell 1: settings**
- Paper: online gradient descent (a weight update after every training example), learning rate 1e-4, momentum 0.9 for CTC; the comparison network used 1e-5
- Batch size is the one real deviation. The paper's batch size is 1. I set 16: 16x fewer updates per epoch, each less noisy, and much faster per epoch on any hardware. The learning rate is unchanged, which makes learning per epoch somewhat slower than the paper's. Whether that matters is empirical (unmeasured here). The honest options: keep 16 and say so, raise the learning rate, or use batch size 1 (slower per epoch: about 5 minutes on this CPU)
- Early stopping: the paper used the 184-utterance validation set. `PATIENCE = 10` epochs without improvement is my choice, not from the paper
- `set_num_threads(4)` only applies on CPU. On this machine PyTorch's default of 12 threads was about 30x slower than 4 (oversubscription)

**Cell 2: objectives**
- CTC objective: negative log probability of the phone sequence, per utterance, averaged over the batch. Same quantity as the section 2 loss
- CE objective: cross entropy summed over each utterance's frames (not averaged over frames), averaged over the batch. This puts both losses on a similar scale (a few thousand for an untrained network), which is why 1e-5 vs 1e-4 is a sensible pair
- `evaluate`: validation pass with the model in eval mode (no input noise) and no gradients. The numbers are directly comparable across epochs
- Stopping on validation *loss* rather than error rate is a simplification; the paper doesn't say what it measured. PER arrives in section 8

**Cell 3: the loop**
- Per epoch: shuffle, one pass of forward / loss / backward / SGD-with-momentum step, then a validation pass
- "train" loss is measured while the weights are changing and with input noise on, so it sits above the validation loss early on. That is normal here
- Keeps a copy of the best weights in memory and returns them, so the final model is the best epoch, not the last
- No gradient clipping (the paper doesn't mention it). If the loss goes to NaN, `torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)` before `opt.step()` is the usual fix

## 6.2 Checkpointing

**Cell 4: saving and loading**
- Saved: weights, the loss history, and `feat_mean` / `feat_std`. The statistics matter: any audio fed to the model later has to be normalised with the training-set numbers
- `fit_or_load`: trains, saves to disk every time validation improves (so a crash or a stopped kernel loses at most the current epoch), then writes a final file with the best weights and the full history
- `RETRAIN = False` reloads the file instead of training, so a rerun of the notebook takes seconds
- Files go in `545/checkpoints/` (add it to `.gitignore`; each is under 1 MB)

**Cell 5: train CTC**
**Cell 6: train the baseline, plot both curves**
- Train and validation loss per epoch. A validation curve that turns upward while train keeps falling is overfitting, and early stopping picks the epoch before that

---

## Where to run it

CPU: an epoch is roughly 2 to 10 minutes depending on the CTC choice, and up to 100 epochs per model, so a full run of both models is many hours. A GPU is worth it.

To prepare a GPU machine:
- `device` in your imports cell already picks CUDA, then MPS, then CPU. Nothing else in the notebook is hard-coded to the CPU
- TIMIT needs to be at `545/data/` on that machine (it's gitignored), and the notebook run from `545/`
- Features are rebuilt each run from the raw audio (about 2 minutes of CPU, 321 MB). Fine to keep; if it gets annoying, the `feats` dict can be cached to disk
- CUDA's CTC backward is not bit-for-bit deterministic, so reruns can differ slightly even with the seed
- Apple MPS: PyTorch's `ctc_loss` isn't supported there as far as I know; set `USE_OWN_CTC = True` (yours is plain tensor ops)
- I haven't run anything on a GPU, so I can't give you real speed numbers
