# %% [CELL 4] What is CTC doing at each timestep?  (one utterance, same log_probs as above)
import matplotlib.pyplot as plt
import numpy as np

utt = 'SI1658'                      # try 'SX235' (has the 'ay ay' repeat), 'SA1', 'SI831' (T=480: dense)
b   = utt_ids.index(utt)
T, L = int(in_lengths[b]), int(tar_lengths[b])

# --- per-utterance slice: drop padding, move to cpu/float64 -------------------------------------------
lp  = log_probs[:T, b].double().cpu()                  # (T, V)
tgt = targets[b, :L].cpu()                              # (L,)
ext = torch.zeros(2 * L + 1, dtype=torch.long)          # interleaved target: _ a _ b _ c _
ext[1::2] = tgt
S    = len(ext)
emit = lp[:, ext]                                       # (T, S): log P(state's token | frame t)


def ctc_forward(emit, ext):
    """alpha[t, s] = log P(being in state s at time t, having emitted a valid prefix). Same rules as CTC()."""
    T, S = emit.shape
    neg = torch.tensor(float('-inf'), dtype=emit.dtype)
    can_skip = torch.zeros(S, dtype=torch.bool)
    can_skip[2:] = ext[2:] != ext[:-2]                  # skipping a blank is legal unless it would merge repeats
    alpha = torch.full((T, S), float('-inf'), dtype=emit.dtype)
    alpha[0, :2] = emit[0, :2]                          # may start on the leading blank or the first label
    for t in range(1, T):
        prev  = alpha[t - 1]
        stay  = prev
        step  = torch.cat([neg[None], prev[:-1]])
        skip  = torch.cat([neg.repeat(2), prev[:-2]])
        skip  = torch.where(can_skip, skip, neg)
        alpha[t] = emit[t] + torch.logsumexp(torch.stack([stay, step, skip]), dim=0)
    return alpha


def ctc_viterbi(emit, ext):
    """Single best path through the lattice: same moves as the forward pass, but max instead of logsumexp."""
    T, S = emit.shape
    neg = torch.tensor(float('-inf'), dtype=emit.dtype)
    can_skip = torch.zeros(S, dtype=torch.bool)
    can_skip[2:] = ext[2:] != ext[:-2]
    score = torch.full((T, S), float('-inf'), dtype=emit.dtype)
    back  = torch.zeros((T, S), dtype=torch.long)       # how many states we moved down to get here: 0, 1 or 2
    score[0, :2] = emit[0, :2]
    for t in range(1, T):
        prev = score[t - 1]
        cand = torch.stack([prev,
                            torch.cat([neg[None], prev[:-1]]),
                            torch.where(can_skip, torch.cat([neg.repeat(2), prev[:-2]]), neg)])
        best, back[t] = cand.max(dim=0)
        score[t] = emit[t] + best
    s = int(S - 1 if score[-1, -1] >= score[-1, -2] else S - 2)   # finish on trailing blank or last label
    path = [s]
    for t in range(T - 1, 0, -1):
        s -= int(back[t, s]); path.append(s)
    return np.array(path[::-1])


alpha     = ctc_forward(emit, ext)
# Backward pass for free: reverse time AND states, and it's the same lattice read right-to-left.
beta      = ctc_forward(emit.flip(0, 1), ext.flip(0)).flip(0, 1)
log_total = torch.logsumexp(alpha[-1, -2:], dim=0)       # end on the last label or the trailing blank
print(f"{utt}:  -log P(target | X) = {-log_total.item():.3f}   torch: {torch_loss[b].item():.3f}")

# gamma[t, s] = P(frame t is in state s | whole utterance, target) - the soft alignment CTC is implicitly learning
gamma = torch.exp(alpha + beta - emit - log_total)
alpha_n = torch.exp(alpha - torch.logsumexp(alpha, dim=1, keepdim=True))   # forward mass, normalised per frame

# --- plot ---------------------------------------------------------------------------------------------
tok    = [vocab_list[i] if i else '_' for i in ext.tolist()]            # blank shown as '_'
cmap   = plt.get_cmap('Blues').copy(); cmap.set_bad('#e4e4e4')           # gray = state unreachable at that frame
reach  = np.isfinite(alpha.numpy()) & np.isfinite(beta.numpy())          # reachable from the start AND can still finish
fig_w  = min(14, max(9, T / 12))
fig, axes = plt.subplots(3, 1, figsize=(fig_w, 11), sharex=True, constrained_layout=True,
                         gridspec_kw={'height_ratios': [1, 1, 1]})

def lattice(ax, M, title, vmax=None):
    im = ax.imshow(np.ma.masked_where(~reach.T, M.numpy().T), aspect='auto', origin='upper', cmap=cmap,
                   vmin=0, vmax=vmax, interpolation='nearest')
    ticks = range(S) if S <= 30 else range(1, S, 2)        # long targets: label the phones only, not the blanks between
    ax.set_yticks(list(ticks)); ax.set_yticklabels([tok[i] for i in ticks], fontsize=9 if S <= 30 else 6)
    ax.set_title(title, loc='left', fontsize=10)
    ax.set_ylabel('state (token)')
    for s in ax.spines.values(): s.set_visible(False)
    return im

# 1. what the network says, frame by frame (only the states that exist in this target)
lattice(axes[0], torch.exp(emit), "1. Network output: P(token | frame), for the tokens in this target (random here, so noise)")
# 2. the forward pass: how much probability mass has reached each state, given everything up to frame t
lattice(axes[1], alpha_n, "2. Forward pass (alpha, normalised per frame): stay, step down 1, or skip a blank. Gray = unreachable", vmax=1)
# 3. posterior alignment after seeing the whole utterance
im = lattice(axes[2], gamma, "3. Alignment posterior (alpha x beta / P(target)): columns sum to 1. Line = best single path (Viterbi)", vmax=1)
best = ctc_viterbi(emit, ext)
axes[2].plot(np.arange(T), best, color='white', lw=2.5, solid_capstyle='round')
axes[2].plot(np.arange(T), best, color='#0b3d6e', lw=1.0, solid_capstyle='round')   # dark core keeps it visible on pale cells
axes[2].set_xlabel('time step (10 ms frames)')
fig.colorbar(im, ax=axes, shrink=0.4, pad=0.02, aspect=30, label='probability')
fig.suptitle(f"CTC lattice for {utt}: \"{TOY_UTTS[utt][0]}\"   ({T} frames, {L} phones, {S} states)", x=0.01, ha='left', fontsize=13)
plt.show()

# sanity: every column of gamma is a distribution, and the best path collapses (merge repeats, drop blanks) to the target
assert torch.allclose(gamma.sum(1), torch.ones(T, dtype=torch.double), atol=1e-6)
collapsed = [tok[s] for i, s in enumerate(best) if tok[s] != '_' and (i == 0 or s != best[i - 1])]
print("best path, collapsed:", ' '.join(collapsed))
print("target               :", ' '.join(vocab_list[i] for i in tgt.tolist()))
assert collapsed == [vocab_list[i] for i in tgt.tolist()], 'best path should collapse to the target'
