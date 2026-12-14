# Sections 7-9 for emotion_classification_gpu.ipynb (experiment code only, no prose). One "# %% <section>" block per cell.
# Every training run is cached in data/full/runs/<name>.{json,npz,pt}: "run all" only trains what is missing or whose settings changed.
# Needs: manifest_ok, EMOTIONS, SEED, device (1); notes / sequences / PITCH (5.x, 4.10); audio_feats / normalized / A_MEAN / AF_DIR (6.x).

# %% 7.1
# 7.1  Inputs and batches: MIDI notes or audio frames, padded per batch
import hashlib, json, time
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

SMOKE = False        # True: ~600 training utterances and 2 epochs, results in data/full/runs_smoke. Only to check that the cells run; learns nothing.
RUN_DIR = Path('data/full/runs_smoke' if SMOKE else 'data/full/runs')
RUN_DIR.mkdir(parents=True, exist_ok=True)

LABEL = {e: i for i, e in enumerate(EMOTIONS)}
split_uids = {s: manifest_ok.loc[manifest_ok.split == s, 'uid'].tolist() for s in ['train', 'val', 'test']}
if SMOKE:
    split_uids = {'train': split_uids['train'][::25], 'val': split_uids['val'][::10], 'test': split_uids['test'][::10]}
y_of = dict(zip(manifest_ok.uid, manifest_ok.emotion.map(LABEL)))

# MIDI input: one (pitch, duration, rest, velocity) row per note (5.6). Duration and rest are log-scaled (long right tail),
# then every column is z-scored with training statistics, like the audio features.
def midi_raw(uid):
    s = sequences[uid].astype(np.float32)
    return np.stack([s[:, 0], np.log1p(s[:, 1]), np.log1p(s[:, 2]), s[:, 3]], axis=1)

_tr = np.concatenate([midi_raw(u) for u in manifest_ok.loc[manifest_ok.split == 'train', 'uid']])
M_MEAN, M_STD = _tr.mean(0), _tr.std(0)
midi_x = {u: ((midi_raw(u) - M_MEAN) / M_STD).astype(np.float32) for u in sequences}
MIDI_COLS = ['pitch', 'dur', 'gap', 'vel']

class SeqInput:
    """What a model reads: get(uid) -> (length, d_in) float32, length(uid) -> int. `fp` identifies the data, so a changed table or feature file never reuses a cached run."""
    def __init__(self, name, kind, get, length, d_in, fp):
        self.name, self.kind, self.get, self.length, self.d_in, self.fp = name, kind, get, length, d_in, fp

_midi_fp = hashlib.md5(PITCH.encode() + b''.join(sequences[u].tobytes() for u in sorted(sequences))).hexdigest()[:10]
def midi_input(cols=(0, 1, 2, 3)):
    cols = list(cols)
    return SeqInput('midi' if cols == [0, 1, 2, 3] else 'midi-' + '+'.join(MIDI_COLS[c] for c in cols), 'midi',
                    lambda u: midi_x[u][:, cols], lambda u: len(midi_x[u]), len(cols), _midi_fp)
MIDI_IN = midi_input()
AUDIO_IN = SeqInput('audio', 'audio', normalized, lambda u: len(audio_feats[u]), 60, f'{AF_DIR.name}:{float(A_MEAN.sum()):.4f}')

def make_batches(uids, inp, batch_size, shuffle, rng=None):
    """Yield (x, lengths, y, uids). Training batches are shuffled; evaluation batches are sorted by length so padding stays small."""
    uids = list(uids)
    if shuffle:
        uids = [uids[i] for i in rng.permutation(len(uids))]
    else:
        uids.sort(key=inp.length)
    for i in range(0, len(uids), batch_size):
        b = uids[i:i + batch_size]
        xs = [torch.from_numpy(inp.get(u)) for u in b]
        yield pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]), torch.tensor([y_of[u] for u in b]), b

print({k: len(v) for k, v in split_uids.items()}, '| MIDI', MIDI_IN.d_in, 'numbers per note | audio', AUDIO_IN.d_in, 'per frame')

# %% 7.1b
# 7.1b  The BiLSTM, training, and the cached runner
class BiLSTMClassifier(nn.Module):
    """BiLSTM over a padded sequence (padding is skipped via packing, so it never reaches the LSTM state), the last hidden state of each
    direction is concatenated, then 256-unit ReLU + dropout + 5-way output, following Zhou et al. (2022) Sec. 4.4."""
    def __init__(self, d_in, hidden=128, layers=1, dropout=0.3, n_classes=len(EMOTIONS)):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)                                # h: (layers * 2, batch, hidden)
        return self.head(torch.cat([h[-2], h[-1]], dim=1))           # last layer, forward and backward


def predict(model, uids, inp, batch_size=256):
    model.eval()
    probs, true, order = [], [], []
    with torch.no_grad():
        for x, n, y, b in make_batches(uids, inp, batch_size, shuffle=False):
            probs.append(model(x.to(device), n).softmax(1).cpu()); true.append(y); order += b
    return summarize(np.array(order), torch.cat(true).numpy(), torch.cat(probs).numpy())


def summarize(uids, true, probs):
    pred = probs.argmax(1)
    return dict(uids=uids, true=true, probs=probs, pred=pred, acc=accuracy_score(true, pred), f1=f1_score(true, pred, average='macro'))


MIDI_HP = dict(epochs=60, batch_size=64, lr=2e-3, hidden=128, layers=1, dropout=0.3, patience=10)
AUDIO_HP = dict(epochs=40, batch_size=64, lr=1e-3, hidden=128, layers=1, dropout=0.3, patience=6)


def train_model(inp, seed, hp, label):
    """Adam, keep the epoch with the best validation accuracy (test is only looked at after training)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = BiLSTMClassifier(inp.d_in, hp['hidden'], hp['layers'], hp['dropout']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'])
    best, best_state, hist, t0 = (-1, 0), None, [], time.time()
    for ep in range(1, hp['epochs'] + 1):
        model.train(); tot, nb = 0.0, 0
        for x, n, y, _ in make_batches(split_uids['train'], inp, hp['batch_size'], True, rng):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x.to(device), n), y.to(device))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item(); nb += 1
        v = predict(model, split_uids['val'], inp)
        hist.append(dict(epoch=ep, loss=tot / nb, val_acc=v['acc'], val_f1=v['f1']))
        if v['acc'] > best[0]:
            best, best_state = (v['acc'], ep), {k: t.detach().clone() for k, t in model.state_dict().items()}
        print(f'{label} epoch {ep:2d}  loss {tot / nb:.3f}  val acc {v["acc"]:.3f}  macro-F1 {v["f1"]:.3f}  ({time.time() - t0:.0f} s)')
        if ep - best[1] >= hp['patience']:
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), best[1], time.time() - t0


def run(inp, seed=SEED, **over):
    """Train (or load from RUN_DIR) one model. The cache key covers the input data, the hyperparameters, the seed and the split sizes, so a stale run is never reused."""
    hp = {**(MIDI_HP if inp.kind == 'midi' else AUDIO_HP), **over}
    if SMOKE:
        hp['epochs'] = 2
    name = f'{inp.name}_h{hp["hidden"]}_l{hp["layers"]}_s{seed}'
    key = hashlib.md5(json.dumps(dict(inp=inp.fp, hp=hp, seed=seed, n={k: len(v) for k, v in split_uids.items()}), sort_keys=True).encode()).hexdigest()[:10]
    jp, zp, pp = (RUN_DIR / f'{name}.{e}' for e in ('json', 'npz', 'pt'))
    if jp.exists() and zp.exists() and json.loads(jp.read_text())['key'] == key:
        meta, z = json.loads(jp.read_text()), np.load(zp)
        out = {s: summarize(z[f'{s}_uids'], z[f'{s}_true'], z[f'{s}_probs']) for s in ('val', 'test')}
        return dict(name=name, hp=hp, seed=seed, hist=pd.DataFrame(meta['hist']), best_epoch=meta['best_epoch'], secs=meta['secs'], loaded=True, **out)
    model, hist, best_ep, secs = train_model(inp, seed, hp, name)
    out = {'val': predict(model, split_uids['val'], inp), 'test': predict(model, split_uids['test'], inp)}
    np.savez(zp, **{f'{s}_{k}': out[s][k] for s in out for k in ('uids', 'true', 'probs')})
    torch.save(model.state_dict(), pp)
    jp.write_text(json.dumps(dict(key=key, hp=hp, seed=seed, hist=hist.to_dict('records'), best_epoch=int(best_ep), secs=secs,
                                  val_acc=out['val']['acc'], test_acc=out['test']['acc'], test_f1=out['test']['f1'])))
    return dict(name=name, hp=hp, seed=seed, hist=hist, best_epoch=best_ep, secs=secs, loaded=False, **out)


def report(r):
    print(f'{r["name"]} ({"loaded from disk" if r["loaded"] else "trained"}; best epoch {r["best_epoch"]}, {r["secs"]:.0f} s): '
          f'val acc {r["val"]["acc"]:.3f} | test acc {r["test"]["acc"]:.3f}, macro-F1 {r["test"]["f1"]:.3f}')

# %% 7.2
# 7.2  MIDI input: (pitch, duration, rest, velocity) per note
midi_res = run(MIDI_IN)
report(midi_res)

# %% 7.3
# 7.3  Audio input: 40 log-mel + 20 MFCC per 10 ms frame (the control)
audio_res = run(AUDIO_IN)
report(audio_res)

# %% 7.4
# 7.4  Side by side: accuracy, macro-F1 and confusion matrices on the test split (chance = 20%), and the learning curves
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (name, r) in zip(axes[:2], [('MIDI', midi_res), ('audio', audio_res)]):
    r = r['test']
    cm = confusion_matrix(r['true'], r['pred'], normalize='true')
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='white' if cm[i, j] > .5 else 'black')
    ax.set_xticks(range(5), EMOTIONS, rotation=30); ax.set_yticks(range(5), EMOTIONS)
    ax.set(title=f'{name}: acc {r["acc"]:.3f}, macro-F1 {r["f1"]:.3f}', xlabel='predicted', ylabel='true')
for name, r in [('MIDI', midi_res), ('audio', audio_res)]:
    axes[2].plot(r['hist'].epoch, r['hist'].val_acc, label=f'{name} val acc')
    axes[2].plot(r['hist'].epoch, r['hist'].loss / r['hist'].loss.max() * .5 + .2, '--', alpha=.5, label=f'{name} train loss (rescaled)')
axes[2].set(xlabel='epoch', ylabel='validation accuracy', title='learning curves'); axes[2].legend(fontsize=8)
fig.tight_layout(); plt.show()

# %% 8.1
# 8.1  Hyperparameters: a small grid for each input, chosen on validation accuracy (test is only reported)
GRID = {'midi': (MIDI_IN, [(h, l) for h in (64, 128, 256) for l in (1, 2)]),
        'audio': (AUDIO_IN, [(128, 1), (256, 1), (128, 2)])}
grid_rows = []
for kind, (inp, cfgs) in GRID.items():
    for h, l in cfgs:
        r = run(inp, hidden=h, layers=l)
        grid_rows.append(dict(input=kind, hidden=h, layers=l, best_epoch=r['best_epoch'], val_acc=r['val']['acc'], test_acc=r['test']['acc'], secs=r['secs']))
grid_df = pd.DataFrame(grid_rows)
print(grid_df.round(3).to_string(index=False))
BEST_HP = {k: {c: int(g.sort_values('val_acc', ascending=False).iloc[0][c]) for c in ('hidden', 'layers')} for k, g in grid_df.groupby('input')}
print('\nchosen on validation:', BEST_HP)

# %% 8.2
# 8.2  Seeds: the chosen configuration repeated, so the MIDI-vs-audio gap comes with a spread
SEEDS = {'midi': [SEED, 1, 2, 3, 4], 'audio': [SEED, 1, 2]}
seed_runs = {k: [run(inp, seed=s, **BEST_HP[k]) for s in SEEDS[k]] for k, inp in [('midi', MIDI_IN), ('audio', AUDIO_IN)]}
rows = []
for k, rs in seed_runs.items():
    acc, f1 = np.array([r['test']['acc'] for r in rs]), np.array([r['test']['f1'] for r in rs])
    rows.append(dict(input=k, seeds=len(rs), **BEST_HP[k], test_acc=acc.mean(), acc_sd=acc.std(ddof=1) if len(rs) > 1 else np.nan,
                     test_f1=f1.mean(), f1_sd=f1.std(ddof=1) if len(rs) > 1 else np.nan, val_acc=np.mean([r['val']['acc'] for r in rs])))
print(pd.DataFrame(rows).round(3).to_string(index=False))
recall = pd.DataFrame({k: np.mean([confusion_matrix(r['test']['true'], r['test']['pred'], normalize='true').diagonal() for r in rs], axis=0)
                       for k, rs in seed_runs.items()}, index=EMOTIONS)
recall['audio - midi'] = recall.audio - recall.midi
print('\nper-emotion recall on test (mean over seeds):')
print(recall.round(3))

# %% 8.3
# 8.3  What does each MIDI column contribute? (all four, each one left out, each one alone; same hyperparameters, a few seeds)
ABL_SEEDS = [SEED, 1]
variants = {'all four': [0, 1, 2, 3]}
variants.update({f'without {MIDI_COLS[c]}': [i for i in range(4) if i != c] for c in range(4)})
variants.update({f'{MIDI_COLS[c]} only': [c] for c in range(4)})
abl_rows = []
for label, cols in variants.items():
    rs = [run(midi_input(cols), seed=s, **BEST_HP['midi']) for s in ABL_SEEDS]
    abl_rows.append(dict(variant=label, test_acc=np.mean([r['test']['acc'] for r in rs]), test_f1=np.mean([r['test']['f1'] for r in rs]),
                         val_acc=np.mean([r['val']['acc'] for r in rs])))
abl = pd.DataFrame(abl_rows).set_index('variant')
print(abl.round(3).to_string())

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(abl.index[::-1], abl.test_acc[::-1]); ax.axvline(.2, color='gray', ls=':', label='chance')
ax.axvline(np.mean([r['test']['acc'] for r in seed_runs['audio']]), color='C3', ls='--', label='audio (mean)')
ax.set(xlabel=f'test accuracy (mean of {len(ABL_SEEDS)} seeds)', title='MIDI columns'); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()

# %% 9.1
# 9.1  One table of test-split predictions: both inputs, averaged over seeds (the share of seeds that got each utterance right)
test_uids = seed_runs['midi'][0]['test']['uids']
def correct_share(rs):
    return pd.Series(np.mean([(pd.Series(r['test']['pred'], index=r['test']['uids']) == pd.Series(r['test']['true'], index=r['test']['uids'])).reindex(test_uids).to_numpy()
                              for r in rs], axis=0), index=test_uids)
an = manifest_ok.set_index('uid').loc[test_uids, ['speaker', 'emotion', 'dur', 'n_words']].copy()
an['midi'], an['audio'] = correct_share(seed_runs['midi']), correct_share(seed_runs['audio'])

# how far each utterance's prosody is from its own speaker's neutral prosody (analysis only: it uses the labels of the training utterances)
NF = ['mean_pitch', 'sd_pitch', 'mean_vel', 'mean_dur', 'mean_gap', 'rate']
uf = notes.groupby('uid').agg(mean_pitch=('pitch', 'mean'), sd_pitch=('pitch', 'std'), mean_vel=('vel', 'mean'), mean_dur=('dur', 'mean'), mean_gap=('gap', 'mean'), n=('pitch', 'size'))
uf['sd_pitch'] = uf.sd_pitch.fillna(0)
uf['rate'] = uf.n / notes.assign(e=notes.on + notes.dur).groupby('uid').e.max()
uf = uf[NF].join(manifest_ok.set_index('uid')[['speaker', 'emotion', 'split']])
neutral = uf[(uf.split == 'train') & (uf.emotion == 'Neutral')].groupby('speaker')[NF].mean()
D = uf[NF] - neutral.loc[uf.speaker].to_numpy()
scale = D[uf.split == 'train'].std()
an['neutral_dist'] = np.sqrt(((D / scale) ** 2).sum(axis=1)).loc[an.index]

def acc_by_bin(col, q=5):
    b = pd.qcut(an[col], q, duplicates='drop')
    return an.groupby(b, observed=True)[['midi', 'audio']].mean().assign(n=an.groupby(b, observed=True).size(), mid=an.groupby(b, observed=True)[col].median())

# %% 9.2
# 9.2  Research question 3a: accuracy against utterance length (quintiles of duration; and of word count)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col in zip(axes, ['dur', 'n_words']):
    t = acc_by_bin(col)
    print(col); print(t.round(3).to_string(), '\n')
    for k in ['midi', 'audio']:
        ax.plot(t.mid, t[k], 'o-', label=k)
    ax.set(xlabel='utterance duration (s)' if col == 'dur' else 'words in the utterance', ylabel='test accuracy (mean over seeds)', title=f'by {col} (quintiles)')
    ax.axhline(.2, color='gray', ls=':'); ax.legend()
fig.tight_layout(); plt.show()

# %% 9.3
# 9.3  Research question 3b: accuracy against distance from the speaker's neutral prosody (all emotions, then without Neutral, which is near 0 by construction)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (title, sel) in zip(axes, [('all test utterances', an.index), ('without Neutral', an.index[an.emotion != 'Neutral'])]):
    keep = an.loc[sel]
    b = pd.qcut(keep.neutral_dist, 5, duplicates='drop')
    t = keep.groupby(b, observed=True)[['midi', 'audio', 'neutral_dist']].agg({'midi': 'mean', 'audio': 'mean', 'neutral_dist': 'median'})
    print(title); print(t.round(3).to_string(), '\n')
    for k in ['midi', 'audio']:
        ax.plot(t.neutral_dist, t[k], 'o-', label=k)
    ax.set(xlabel='distance from the speaker\'s neutral prosody (z-units, median of the quintile)', ylabel='test accuracy', title=title)
    ax.axhline(.2, color='gray', ls=':'); ax.legend()
fig.tight_layout(); plt.show()
print('median distance per emotion:'); print(an.groupby('emotion').neutral_dist.median().loc[EMOTIONS].round(2).to_string())

# %% 9.4
# 9.4  Where does each input fail? Per speaker, and which utterances only one input gets right
print('accuracy per speaker (test):'); print(an.groupby('speaker')[['midi', 'audio']].mean().round(3).T.to_string(), '\n')
mid_ok, aud_ok = an.midi > .5, an.audio > .5
agree = pd.crosstab(mid_ok.map({True: 'MIDI right', False: 'MIDI wrong'}), aud_ok.map({True: 'audio right', False: 'audio wrong'}))
print('utterances (a seed majority counts as right):'); print(agree.to_string(), '\n')
print('only audio right, by emotion (what the MIDI conversion loses):'); print(an[~mid_ok & aud_ok].emotion.value_counts().reindex(EMOTIONS, fill_value=0).to_string())
print('only MIDI right, by emotion:'); print(an[mid_ok & ~aud_ok].emotion.value_counts().reindex(EMOTIONS, fill_value=0).to_string())
