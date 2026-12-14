# Section 7. One block per notebook code cell, split by the "# %% [CELL n]" markers.
# Paste order: CELL 1 -> 7.1 (the two Viterbi functions), CELL 2 -> 7.1 (checks), CELL 3 -> 7.2.
# Needs from earlier: ctc_model / ce_model with their BEST weights loaded (the 6.3 cell does this), val_ds / test_ds (4.3),
# manifest, read_sphere, HOP / SR, vocab_list, np / torch / plt.


# %% [CELL 1]  7.1  Viterbi forced alignment: the best path through the lattice, given the phones we know were said
def ctc_force_align(log_probs, ids):
    """log_probs (T, V) from the CTC model, ids (L,) the known phone sequence  ->  (state per frame (T,), log prob of that path)
    A state is a position in the blank-interleaved target: 0 = blank, 1 = phone 0, 2 = blank, 3 = phone 1, ..., 2L = blank."""
    lp  = log_probs.numpy()
    ext = np.zeros(2 * len(ids) + 1, dtype=int); ext[1::2] = ids.numpy()
    T, S = len(lp), len(ext)
    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (ext[2:] != 0) & (ext[2:] != ext[:-2])          # s-2 -> s only into a phone, and only if it differs from the one before the blank
    score = np.full((T, S), -np.inf); back = np.zeros((T, S), dtype=int)
    score[0, :2] = lp[0, ext[:2]]                                  # a path starts on the first blank or the first phone
    for t in range(1, T):
        prev = score[t - 1]
        cand = np.stack([prev, np.r_[-np.inf, prev[:-1]], np.r_[-np.inf, -np.inf, prev[:-2]]])    # stay, step one state, skip a blank
        cand[2, ~can_skip] = -np.inf
        back[t] = cand.argmax(0)                                   # how many states back this state came from: 0, 1 or 2
        score[t] = cand.max(0) + lp[t, ext]
    s = S - 1 if score[-1, S - 1] >= score[-1, S - 2] else S - 2   # a path ends on the last blank or the last phone
    best, path = score[-1, s], np.empty(T, dtype=int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= back[t, s]
    return torch.from_numpy(path), best

def ce_force_align(log_probs, ids):
    """log_probs (T, 61) from the cross-entropy model (phone p is column p - 1), ids (L,)  ->  (phone position per frame (T,), log prob)
    No blanks: every frame belongs to some phone, each phone gets at least one frame, and the phones come in order."""
    lp = log_probs.numpy()[:, ids.numpy() - 1]                     # (T, L): how likely each target phone is at each frame
    T, L = lp.shape
    score = np.full((T, L), -np.inf); back = np.zeros((T, L), dtype=int)
    score[0, 0] = lp[0, 0]
    for t in range(1, T):
        prev = score[t - 1]
        cand = np.stack([prev, np.r_[-np.inf, prev[:-1]]])         # stay on this phone, or move to the next one
        back[t] = cand.argmax(0)
        score[t] = cand.max(0) + lp[t]
    j, best, path = L - 1, score[-1, L - 1], np.empty(T, dtype=int)
    for t in range(T - 1, -1, -1):
        path[t] = j
        j -= back[t, j]
    return torch.from_numpy(path), best

def phone_starts_ms(path, label_states):
    """first frame each phone's state is on the path -> milliseconds. Frame t is centred on sample t * HOP, as in encode()."""
    return np.searchsorted(path.numpy(), label_states, side='left') * HOP / SR * 1000

@torch.no_grad()
def log_posteriors(model, item):
    """one dataset item -> (T, V) log probabilities, model in eval mode"""
    model.eval()
    return model(item['x'][None].to(device), torch.tensor([len(item['x'])])).log_softmax(-1)[0].cpu()


# %% [CELL 2]  7.1  Checks: the path collapses back to the phones we asked for, and it can't beat the sum over all paths
checked = []
for item in [val_ds[i] for i in range(0, len(val_ds), 9)]:                         # 21 validation utterances
    ids, L = item['ids'], len(item['ids'])
    lp = log_posteriors(ctc_model, item)
    path, best = ctc_force_align(lp, ids)
    ext = np.zeros(2 * L + 1, dtype=int); ext[1::2] = ids.numpy()
    collapsed = ext[path.numpy()]
    collapsed = collapsed[np.r_[True, collapsed[1:] != collapsed[:-1]]]                        # merge repeats, then drop blanks: the CTC collapse
    assert (collapsed[collapsed != 0] == ids.numpy()).all(), item['utt']
    total = -torch.nn.functional.ctc_loss(lp[:, None], ids[None], torch.tensor([len(lp)]), torch.tensor([L]), blank=0, reduction='sum').item()
    assert best <= total + 1e-3, item['utt']                                       # one path is part of the total, so it can't beat it
    checked.append((item['utt'], best, total))

    lp_ce = log_posteriors(ce_model, item)
    path_ce, _ = ce_force_align(lp_ce, ids)
    assert path_ce[0] == 0 and path_ce[-1] == L - 1 and (path_ce.diff() <= 1).all() and (path_ce.diff() >= 0).all()
print("CTC paths collapse to the right phones and score at most the total probability; CE paths visit every phone once, in order.")
utt, best, total = checked[0]
print(f"e.g. {utt}: best path log prob {best:.1f}, versus the log probability of all paths together {total:.1f}")


# %% [CELL 3]  7.2  What the forced alignment looks like, for both models
item = test_ds[0]
ids, L = item['ids'], len(item['ids'])
T = len(item['x'])
secs = T * HOP / SR
meta = manifest[manifest.utt == item['utt']].iloc[0]
audio = read_sphere(meta.stem + '.WAV')[:T * HOP]

lp_ctc, lp_ce = log_posteriors(ctc_model, item), log_posteriors(ce_model, item)
path_ctc, _   = ctc_force_align(lp_ctc, ids)
path_ce, _    = ce_force_align(lp_ce, ids)
names = [vocab_list[i] for i in ids.tolist()]
truth = item['bounds_ms'].numpy() / 1000

fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True, gridspec_kw=dict(height_ratios=[1, 2, 2]))
axes[0].plot(np.arange(len(audio)) / SR, audio.numpy(), lw=0.4, color='#1f5fa8')
axes[0].set_ylabel('waveform'); axes[0].set_title(f"{item['utt']}   (grey lines: TIMIT's hand-labelled phone starts)", loc='left', fontsize=11)
for s, n in zip(truth, names):
    axes[0].axvline(s, color='#999999', lw=0.5)

# the probability of each target phone at each frame (the CTC picture gets a bottom row for the blank), with the Viterbi path on top
ctc_rows = torch.cat([lp_ctc[:, :1], lp_ctc[:, ids]], dim=1).exp().T.numpy()       # (L + 1, T): row 0 = blank, row j + 1 = phone j
ce_rows  = lp_ce[:, ids - 1].exp().T.numpy()                                       # (L, T)
ys_ctc   = np.where(path_ctc.numpy() % 2 == 1, (path_ctc.numpy() + 1) // 2, 0)     # a phone state -> that phone's row, a blank state -> row 0
for ax, rows, ys, ticks, title in ((axes[1], ctc_rows, ys_ctc, ['<blank>'] + names, 'CTC'),
                                    (axes[2], ce_rows, path_ce.numpy(), names, 'Cross entropy')):
    ax.imshow(rows, aspect='auto', origin='lower', cmap='Blues', vmin=0, vmax=1, extent=[0, secs, -0.5, len(rows) - 0.5])
    ax.step(np.arange(T) * HOP / SR, ys, where='mid', color='#d95f02', lw=1.2)
    ax.set_yticks(range(len(ticks))); ax.set_yticklabels(ticks, fontsize=6)
    for s in truth:
        ax.axvline(s, color='#999999', lw=0.4)
    ax.set_ylabel(title)
axes[2].set_xlabel('seconds')
plt.show()
