# %% [CELL 4] The CTC loss in one picture: add up every valid alignment
# Tiny case so we can literally list every path: the first 3 phones of 'SX235' ("ay ay dx") over 6 frames.
import itertools
import matplotlib.pyplot as plt
import numpy as np

toy_vocab = ['_', 'ay', 'dx']                       # index 0 is the blank, as always
toy_tgt   = [1, 1, 2]                               # ay ay dx  (a repeat, so a blank is required between the two ay's)
T_toy     = 6
ext       = [0, 1, 0, 1, 0, 2, 0]                   # _ ay _ ay _ dx _   (blanks interleaved)
S         = len(ext)

torch.manual_seed(1)
toy_lp = torch.randn(T_toy, 1, len(toy_vocab)).log_softmax(-1)      # (T, batch=1, V): any probabilities will do
P = toy_lp[:, 0].exp().numpy()                                      # P[t, token]

# every legal path: start on state 0 or 1, each frame stay / step / skip a blank (not allowed between repeats), end on the last two states
def legal_next(s):
    yield s
    if s + 1 < S: yield s + 1
    if s + 2 < S and ext[s + 2] != ext[s]: yield s + 2
paths = []
def walk(path):
    if len(path) == T_toy:
        if path[-1] >= S - 2: paths.append(tuple(path))
        return
    for n in legal_next(path[-1]): walk(path + [n])
for s0 in (0, 1): walk([s0])

path_prob = np.array([np.prod([P[t, ext[s]] for t, s in enumerate(p)]) for p in paths])
total     = path_prob.sum()
order     = np.argsort(-path_prob)
show      = paths[order[0]]                                         # highlight the most probable path

# --- check: summing every path by hand IS the loss ---
mine  = CTC(toy_lp.to(device), torch.tensor([toy_tgt]), torch.tensor([T_toy]), torch.tensor([3]))
ref   = torch.nn.functional.ctc_loss(toy_lp.to(device), torch.tensor([toy_tgt]).to(device), torch.tensor([T_toy]), torch.tensor([3]), blank=0, reduction='none')
print(f"{len(paths)} valid paths.  sum of their probabilities = {total:.5f}")
print(f"-log(sum)   = {-np.log(total):.4f}\nmy CTC      = {mine.item():.4f}\ntorch CTC   = {ref.item():.4f}")

# --- plot ---
dark, mid, light = '#1f5fa8', '#9ec3e6', '#d5d9de'
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={'width_ratios': [1.1, 1]}, constrained_layout=True)

# left: the lattice. every legal move in light gray, one path highlighted
for t in range(T_toy):
    for s in range(S):
        if t + 1 < T_toy:
            for n in legal_next(s): ax1.plot([t, t + 1], [s, n], color=light, lw=1, zorder=1)
ax1.scatter(np.repeat(np.arange(T_toy), S), np.tile(np.arange(S), T_toy), s=40, color=light, zorder=2)
ax1.plot(range(T_toy), show, color=dark, lw=2.5, marker='o', ms=7, zorder=3)
ax1.set_yticks(range(S)); ax1.set_yticklabels([toy_vocab[i] for i in ext]); ax1.invert_yaxis()
ax1.set_xticks(range(T_toy)); ax1.set_xticklabels([f't={t}' for t in range(T_toy)])
ax1.set_title('One valid alignment out of many', loc='left', fontsize=11)
ax1.set_xlabel('highlighted path (most probable):  ' + ' '.join(toy_vocab[ext[s]] for s in show), color=dark)
for sp in ax1.spines.values(): sp.set_visible(False)
ax1.tick_params(length=0)

# right: each valid path's probability, and their sum
ax2.barh(range(len(paths)), path_prob[order], color=[dark if i == 0 else mid for i in range(len(paths))], height=0.8)
ax2.invert_yaxis(); ax2.set_yticks([]); ax2.set_xlabel('probability of that path')
ax2.set_title(f'All {len(paths)} valid alignments', loc='left', fontsize=11)
ax2.text(0.97, 0.55, f'sum = {total:.4f}\nloss = -log(sum) = {-np.log(total):.2f}', transform=ax2.transAxes, ha='right', fontsize=11)
for sp in ('top', 'right', 'left'): ax2.spines[sp].set_visible(False)
plt.show()
