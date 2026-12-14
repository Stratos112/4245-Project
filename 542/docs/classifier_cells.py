# %% hybrid
# 4.7b  Use the winning pitch configuration (hyb:pyin_f640+yin_800, chosen in the GPU screening notebook) instead of plain pYIN
# Same columns as the table built in 4.6-4.7, with pitch and the speaker-relative values already computed for the winner.
PITCH = 'hyb_pyin_f640_yin_800'
words = pd.read_csv(f'data/full/prosody_{PITCH}.csv', keep_default_na=False, na_values=[''])
assert set(words.uid) == set(manifest_ok.uid) and len(words) == len(mfa)
print(words.shape, f'{words.f0_hz.isna().mean():.1%} of words without a pitch')

# %% 7.1 head (markdown-free code cell)
# 7.1  Data: padded batches for either input (MIDI note sequences or audio frames), and the BiLSTM
import time
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

LABEL = {e: i for i, e in enumerate(EMOTIONS)}
split_uids = {s: manifest_ok.loc[manifest_ok.split == s, 'uid'].tolist() for s in ['train', 'val', 'test']}
y_of = dict(zip(manifest_ok.uid, manifest_ok.emotion.map(LABEL)))

# MIDI input: one (pitch, duration, rest, velocity) row per note (5.6). Duration and rest are log-scaled (long right tail),
# then every column is z-scored with training statistics, like the audio features.
def midi_raw(uid):
    s = sequences[uid].astype(np.float32)
    return np.stack([s[:, 0], np.log1p(s[:, 1]), np.log1p(s[:, 2]), s[:, 3]], axis=1)

_tr = np.concatenate([midi_raw(u) for u in split_uids['train']])
M_MEAN, M_STD = _tr.mean(0), _tr.std(0)
midi_input = lambda uid: (midi_raw(uid) - M_MEAN) / M_STD
audio_input = normalized                                            # 6.2

def make_batches(uids, get_x, batch_size, shuffle, rng=None):
    """Yield (x, lengths, y). Training batches are shuffled; evaluation batches are sorted by length so padding stays small."""
    uids = list(uids)
    if shuffle:
        uids = [uids[i] for i in rng.permutation(len(uids))]
    else:
        uids.sort(key=lambda u: len(sequences[u]) if get_x is midi_input else len(audio_feats[u]))
    for i in range(0, len(uids), batch_size):
        b = uids[i:i + batch_size]
        xs = [torch.from_numpy(get_x(u)) for u in b]
        yield (pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]),
               torch.tensor([y_of[u] for u in b]), b)


class BiLSTMClassifier(nn.Module):
    """BiLSTM over a padded sequence (padding is skipped via packing, so it never reaches the LSTM state), the last hidden state of each
    direction is concatenated, then 256-unit ReLU + dropout + 5-way output, following Zhou et al. (2022) Sec. 4.4."""
    def __init__(self, d_in, hidden=128, layers=1, dropout=0.3, n_classes=len(EMOTIONS)):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)                                # h: (layers * 2, batch, hidden)
        return self.head(torch.cat([h[-2], h[-1]], dim=1))           # last layer, forward and backward


def evaluate(model, uids, get_x, batch_size=256):
    model.eval()
    pred, true, order = [], [], []
    with torch.no_grad():
        for x, n, y, b in make_batches(uids, get_x, batch_size, shuffle=False):
            pred.append(model(x.to(device), n).argmax(1).cpu()); true.append(y); order += b
    pred, true = torch.cat(pred).numpy(), torch.cat(true).numpy()
    return dict(acc=accuracy_score(true, pred), f1=f1_score(true, pred, average='macro'), pred=pred, true=true, uids=order)


def fit(name, get_x, d_in, epochs=30, batch_size=64, lr=2e-3, hidden=128, layers=1, dropout=0.3, patience=6, seed=SEED, verbose=True):
    """Train with Adam, keep the epoch with the best validation accuracy (test is only looked at once, at the end)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = BiLSTMClassifier(d_in, hidden, layers, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, hist, t0 = (-1, 0), None, [], time.time()
    for ep in range(1, epochs + 1):
        model.train(); tot, nb = 0.0, 0
        for x, n, y, _ in make_batches(split_uids['train'], get_x, batch_size, True, rng):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x.to(device), n), y.to(device))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item(); nb += 1
        v = evaluate(model, split_uids['val'], get_x)
        hist.append(dict(epoch=ep, loss=tot / nb, val_acc=v['acc'], val_f1=v['f1']))
        if v['acc'] > best[0]:
            best, best_state = (v['acc'], ep), {k: t.detach().clone() for k, t in model.state_dict().items()}
        if verbose:
            print(f'{name} epoch {ep:2d}  loss {tot / nb:.3f}  val acc {v["acc"]:.3f}  macro-F1 {v["f1"]:.3f}  ({time.time() - t0:.0f} s)')
        if ep - best[1] >= patience:
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), best[1]

# %% 7.2
# 7.2  MIDI input: (pitch, duration, rest, velocity) per note

t_midi = time.time()
midi_model, midi_hist, midi_best = fit('MIDI', midi_input, 4, epochs=60, batch_size=64, lr=2e-3, patience=10)
midi_test = evaluate(midi_model, split_uids['test'], midi_input)
midi_val = evaluate(midi_model, split_uids['val'], midi_input)
print(f'\nMIDI (best epoch {midi_best}): val acc {midi_val["acc"]:.3f} | test acc {midi_test["acc"]:.3f}, macro-F1 {midi_test["f1"]:.3f}  ({time.time() - t_midi:.0f} s)')

# %% 7.3
# 7.3  Audio input: 40 log-mel + 20 MFCC per 10 ms frame (the control)
AUDIO_EPOCHS = 20                      # CPU-friendly; raise on the GPU machine
t_audio = time.time()
audio_model, audio_hist, audio_best = fit('audio', audio_input, 60, epochs=AUDIO_EPOCHS, batch_size=64, lr=1e-3, patience=5)
audio_test = evaluate(audio_model, split_uids['test'], audio_input)
audio_val = evaluate(audio_model, split_uids['val'], audio_input)
print(f'\naudio (best epoch {audio_best}): val acc {audio_val["acc"]:.3f} | test acc {audio_test["acc"]:.3f}, macro-F1 {audio_test["f1"]:.3f}  ({time.time() - t_audio:.0f} s)')

# %% 7.4
# 7.4  Side by side: accuracy, macro-F1 and confusion matrices on the test split (chance = 20%)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, r) in zip(axes, [('MIDI', midi_test), ('audio', audio_test)]):
    cm = confusion_matrix(r['true'], r['pred'], normalize='true')
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='white' if cm[i, j] > .5 else 'black')
    ax.set_xticks(range(5), EMOTIONS, rotation=30); ax.set_yticks(range(5), EMOTIONS)
    ax.set(title=f'{name}: acc {r["acc"]:.3f}, macro-F1 {r["f1"]:.3f}', xlabel='predicted', ylabel='true')
fig.tight_layout(); plt.show()
