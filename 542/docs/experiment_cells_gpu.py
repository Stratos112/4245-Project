# Source of the reorganized experiment cells in emotion_classification_gpu.ipynb (sections 5.6 to 9). Cells are separated by "# %% cell", in the order:
# 5.6, 6.6, 7.1, 8.1, 8.2, 8.3, 9.1, 9.2, 9.3, 9.4. (7.1b is patched in place: the run name gets a dropout suffix when it is not the default.)
# One registry of inputs (7.1), one comparison (8.2), one set of seeds; section 9 reads the same runs.

# %% cell
# 5.6  The representation the BiLSTM starts from: one (pitch, duration, rest, velocity) row per word, and how small that is (bend and spectral balance are added in 7.1)
FEATS = ['pitch', 'dur', 'gap', 'vel']
sequences = {u: g[FEATS].to_numpy(dtype=np.int16) for u, g in notes.groupby('uid')}      # uid -> (n_words, 4)

n_notes = np.mean([len(s) for s in sequences.values()])
audio_numbers = ((manifest_ok.dur * 100).round() + 1).mean() * 60                       # ~frames x (40 log-mel + 20 MFCC)
print(f'{len(sequences)} sequences; {n_notes:.1f} notes per utterance')
for label, per_note in [('pitch, duration, rest, velocity', len(FEATS)), ('+ bend, arch', len(FEATS) + len(BEND_COLS)), ('+ bend, arch, spectral balance', len(FEATS) + len(BEND_COLS) + 1)]:
    print(f'{label:34s} {per_note} numbers per note, {n_notes * per_note:5.0f} per utterance -> audio features ({audio_numbers:,.0f}) are {audio_numbers / (n_notes * per_note):,.0f}x more')


# %% cell
# 6.6  Frame-level prosody every 10 ms (inputs for the audio-side ladder in 8.2): the quantities the MIDI notes summarize, without the one-note-per-word reduction
# The audio input of section 7 (40 log-mel + 20 MFCC) has no explicit pitch track. These frame features separate two questions: how much is lost by reducing prosody to notes
# (time resolution), and how much is the spectrum worth beyond prosody (timbre, articulation).
FRAME_COLS = ['f0', 'voiced', 'loud', 'alpha', 'mfcc1', 'mfcc2', 'mfcc3', 'mfcc4']
_R = tracks('rms', ALL_UIDS)
_T, _off = [tracks(n, ALL_UIDS) for n in parts(WINNER)], _R['off']
_V = [voiced_mask(T, _R) for T in _T]
f0_frame = np.where(_V[0], _T[0]['f0'], np.where(_V[1], _T[1]['f0'], np.nan)) if len(_T) == 2 else np.where(_V[0], _T[0]['f0'], np.nan)    # pYIN's pitch, YIN's where pYIN has none
voiced_frame = np.isfinite(f0_frame)
uid_ix = np.repeat(np.arange(len(ALL_UIDS)), np.diff(_off))
spk_frame = np.array([u[:4] for u in ALL_UIDS])[uid_ix]
train_frame = (manifest_ok.set_index('uid').split.reindex(ALL_UIDS).to_numpy() == 'train')[uid_ix]
_ref = words.assign(speaker=words.speaker.astype(str).str.zfill(4)).groupby('speaker')[['f0_ref', 'db_ref']].first()      # each speaker's own pitch and loudness reference (5.1, label-free)

f0_st = np.where(voiced_frame, 12 * np.log2(np.where(voiced_frame, f0_frame, 1.0) / _ref.f0_ref.reindex(spk_frame).to_numpy()), 0.0)
loud = np.maximum(_R['db'] - _ref.db_ref.reindex(spk_frame).to_numpy(), -60.0)                                                    # dB relative to the speaker, floored: digital silence is not a loudness
alpha_med = {s: np.median(alpha[(spk_frame == s) & train_frame & voiced_frame]) for s in SPEAKERS}
alpha_rel = alpha - np.array([alpha_med[s] for s in SPEAKERS])[np.searchsorted(SPEAKERS, spk_frame)]                              # spectral balance (6.4) relative to the speaker
mfcc14 = np.concatenate([audio_feats[u][:, 41:45] for u in ALL_UIDS]).astype(np.float32)                                          # coarse spectral envelope: cepstral coefficients 1-4 (0 is the level)
F = np.column_stack([f0_st, voiced_frame, loud, alpha_rel, mfcc14]).astype(np.float32)
assert len(F) == len(alpha) == _off[-1]
F_MEAN, F_STD = F[train_frame].mean(0), F[train_frame].std(0)                                                                      # training frames only
frame_x = {u: ((F[_off[i]:_off[i + 1]] - F_MEAN) / F_STD).astype(np.float32) for i, u in enumerate(ALL_UIDS)}
assert all(len(frame_x[u]) == len(audio_feats[u]) for u in ALL_UIDS)

emo_frame = manifest_ok.set_index('uid').emotion.reindex(ALL_UIDS).to_numpy()[uid_ix]
print(pd.DataFrame({'voiced %': pd.Series(voiced_frame).groupby(emo_frame).mean() * 100, 'pitch (st, voiced)': pd.Series(f0_st[voiced_frame]).groupby(emo_frame[voiced_frame]).mean(),
                    'loudness (dB)': pd.Series(loud).groupby(emo_frame).mean(), 'alpha (dB)': pd.Series(alpha_rel[voiced_frame]).groupby(emo_frame[voiced_frame]).mean()}).loc[EMOTIONS].round(2))


# %% cell
# 7.1  Inputs and batches: every input the experiments compare is defined here, once (MIDI notes in several versions, audio frames in several versions)
import hashlib, json, time
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

SMOKE = False        # True: ~600 training utterances, 2 epochs, 2 seeds, results in data/full/runs_smoke. Only to check that the cells run; learns nothing.
RUN_DIR = Path('data/full/runs_smoke' if SMOKE else 'data/full/runs')
RUN_DIR.mkdir(parents=True, exist_ok=True)

LABEL = {e: i for i, e in enumerate(EMOTIONS)}
split_uids = {s: manifest_ok.loc[manifest_ok.split == s, 'uid'].tolist() for s in ['train', 'val', 'test']}
if SMOKE:
    split_uids = {'train': split_uids['train'][::25], 'val': split_uids['val'][::10], 'test': split_uids['test'][::10]}
y_of = dict(zip(manifest_ok.uid, manifest_ok.emotion.map(LABEL)))

# MIDI columns. The four basic ones come from `sequences` (5.6): duration and rest are log-scaled (long right tail). Bend / arch (5.3b) and spectral balance / loudness contour (6.4)
# are in semitones / dB, missing values (a word without a usable contour) become the training mean. Every column is z-scored with the training words only, like the audio features.
BASIC = ['pitch', 'dur', 'gap', 'vel']
_train_uids = manifest_ok.loc[manifest_ok.split == 'train', 'uid']


def midi_raw(uid):
    s = sequences[uid].astype(np.float32)
    return np.stack([s[:, 0], np.log1p(s[:, 1]), np.log1p(s[:, 2]), s[:, 3]], axis=1)


def normalize_words(raw):
    tr = np.concatenate([raw[u] for u in _train_uids])
    mu, sd = np.nanmean(tr, axis=0), np.nanstd(tr, axis=0)
    return {u: np.nan_to_num((r - mu) / sd, nan=0.0).astype(np.float32) for u, r in raw.items()}


midi_x = normalize_words({u: midi_raw(u) for u in sequences})
bend_x, spec_x = normalize_words(bend_raw), normalize_words(spec_raw)       # spec columns: SPEC_COLS = tilt, lbend, larch (6.4)


class SeqInput:
    """What a model reads: get(uid) -> (length, d_in) float32, length(uid) -> int. `fp` identifies the data, so a changed table or feature file never reuses a cached run."""
    def __init__(self, name, kind, get, length, d_in, fp):
        self.name, self.kind, self.get, self.length, self.d_in, self.fp = name, kind, get, length, d_in, fp


_midi_fp = hashlib.md5(PITCH.encode() + b''.join(sequences[u].tobytes() for u in sorted(sequences))).hexdigest()[:10]
_bend_fp = hashlib.md5(_midi_fp.encode() + b''.join(bend_x[u].tobytes() for u in sorted(bend_x))).hexdigest()[:10]
_spec_fp = hashlib.md5(_bend_fp.encode() + b''.join(spec_x[u].tobytes() for u in sorted(spec_x))).hexdigest()[:10]
_frame_fp = hashlib.md5(b''.join(frame_x[u].tobytes() for u in sorted(frame_x))).hexdigest()[:10]


def midi_input(basic=(0, 1, 2, 3), bend=False, spec=()):
    """basic: indices into BASIC (pitch, dur, gap, vel); bend: add bend + arch; spec: indices into SPEC_COLS (0 tilt, 1 lbend, 2 larch).
    The name lists what is in it, e.g. 'midi', 'midi+bend', 'midi+bend+tilt', 'midi-pitch' (pitch only), 'bend'."""
    basic, spec = list(basic), list(spec)
    base = '' if not basic else 'midi' if basic == [0, 1, 2, 3] else 'midi-' + '+'.join(BASIC[c] for c in basic)
    name = '+'.join(p for p in [base, 'bend' if bend else '', *[SPEC_COLS[c] for c in spec]] if p)
    get = lambda u: np.concatenate([midi_x[u][:, basic]] + ([bend_x[u]] if bend else []) + ([spec_x[u][:, spec]] if spec else []), axis=1)
    return SeqInput(name, 'midi', get, lambda u: len(midi_x[u]), len(basic) + 2 * bend + len(spec), _spec_fp if spec else _bend_fp if bend else _midi_fp)


AUDIO_IN = SeqInput('audio', 'audio', normalized, lambda u: len(audio_feats[u]), 60, f'{AF_DIR.name}:{float(A_MEAN.sum()):.4f}')


def frame_input(name, cols, with_audio=False):
    """cols: indices into FRAME_COLS (6.6). with_audio: the 60 audio numbers as well."""
    get = (lambda u: np.concatenate([normalized(u), frame_x[u][:, cols]], axis=1)) if with_audio else (lambda u: frame_x[u][:, cols])
    return SeqInput(name, 'audio', get, lambda u: len(audio_feats[u]), len(cols) + 60 * with_audio, f'{AUDIO_IN.fp}:{_frame_fp}' if with_audio else _frame_fp)


INPUTS = {}
def register(inp):
    INPUTS[inp.name] = inp
    return inp.name

# the MIDI representation, built up: four basic columns, + bend, + spectral balance (CC 74), + loudness contour (CC 11), + both
for _inp in [midi_input(), midi_input(bend=True), midi_input(bend=True, spec=[0]), midi_input(bend=True, spec=[1, 2]), midi_input(bend=True, spec=[0, 1, 2])]:
    register(_inp)
FINAL = 'midi+bend+tilt'      # the representation the rest of the notebook reports: every column that helped (the loudness contour did not), 7 numbers per note


def final_without(group):
    return midi_input([c for c in range(4) if BASIC[c] != group], bend=group != 'bend', spec=[] if group == 'tilt' else [0])


def only(group):
    return midi_input([BASIC.index(group)] if group in BASIC else [], bend=group == 'bend', spec=[0] if group == 'tilt' else [])


ABLATE = ['pitch', 'dur', 'gap', 'vel', 'bend', 'tilt']
for _g in ABLATE:
    register(final_without(_g)); register(only(_g))

# the audio side, built up: frame-level prosody, + spectral balance, + 4 cepstral coefficients, all 60 audio numbers, those plus the pitch / loudness frames
register(AUDIO_IN)
LADDER = [register(frame_input('fr-pitch+loud', [0, 1, 2])), register(frame_input('fr-pitch+loud+alpha', [0, 1, 2, 3])),
          register(frame_input('fr-pitch+loud+alpha+mfcc1-4', list(range(8)))), 'audio', register(frame_input('audio+pitch+loud', [0, 1, 2], with_audio=True))]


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

print({k: len(v) for k, v in split_uids.items()})
print(pd.DataFrame({'kind': [i.kind for i in INPUTS.values()], 'numbers per step': [i.d_in for i in INPUTS.values()]}, index=list(INPUTS)).to_string())


# %% cell
# 8.1  Hyperparameters: a small grid, chosen on validation accuracy (test is only reported). The baseline MIDI and the final MIDI each get their own; the audio input gets its own.
GRID = {'midi': [(h, l, d) for h in (64, 128, 256) for l in (1, 2) for d in (0.3, 0.5)]}
AUDIO_GRID = [(128, 1, 0.3), (256, 1, 0.3), (128, 2, 0.3)]
GRID_SEEDS = [SEED, 1]
if SMOKE:
    GRID['midi'], AUDIO_GRID, GRID_SEEDS = GRID['midi'][:2], AUDIO_GRID[:2], GRID_SEEDS[:1]
grid_rows = []
for name, cfgs in [('midi', GRID['midi']), (FINAL, GRID['midi']), ('audio', AUDIO_GRID)]:
    for h, l, d in cfgs:
        rs = [run(INPUTS[name], seed=s, hidden=h, layers=l, dropout=d) for s in (GRID_SEEDS if name != 'audio' else [SEED])]
        grid_rows.append(dict(input=name, hidden=h, layers=l, dropout=d, best_epoch=np.mean([r['best_epoch'] for r in rs]), val_acc=np.mean([r['val']['acc'] for r in rs]),
                              test_acc=np.mean([r['test']['acc'] for r in rs]), secs=np.mean([r['secs'] for r in rs])))
grid_df = pd.DataFrame(grid_rows)
print(grid_df.round(3).to_string(index=False))
best = lambda name: {c: (float(v) if c == 'dropout' else int(v)) for c, v in grid_df[grid_df.input == name].sort_values('val_acc', ascending=False).iloc[0][['hidden', 'layers', 'dropout']].items()}
BEST_HP = {'midi': {'midi': best('midi'), FINAL: best(FINAL)}, 'audio': best('audio')}
print('\nchosen on validation:', BEST_HP)


def hp_of(name):
    """The baseline MIDI uses its own best setting, every other MIDI input the final MIDI's, every audio-side input the audio's."""
    if INPUTS[name].kind == 'audio':
        return BEST_HP['audio']
    return BEST_HP['midi'].get(name, BEST_HP['midi'][FINAL])


# %% cell
# 8.2  The comparison: every input, same split, same seeds, one table. Differences are paired (same seed, same hyperparameters rule) against the reference named in the table.
SEEDS = {'chain': [SEED, 1, 2, 3, 4], 'ablation': [SEED, 1, 2], 'ladder': [SEED, 1, 2]}
if SMOKE:
    SEEDS = {k: v[:2] for k, v in SEEDS.items()}
CHAIN = ['midi', 'midi+bend', 'midi+bend+tilt', 'midi+bend+lbend+larch', 'midi+bend+tilt+lbend+larch']
CHAIN_REF = {'midi': None, 'midi+bend': 'midi', 'midi+bend+tilt': 'midi+bend', 'midi+bend+lbend+larch': 'midi+bend', 'midi+bend+tilt+lbend+larch': 'midi+bend'}
PLAN = [('A. MIDI, built up (reference: the step it adds to)', n, SEEDS['chain'], CHAIN_REF[n]) for n in CHAIN]
PLAN += [('B. Final MIDI, one group left out / one group alone (reference: final MIDI)', final_without(g).name, SEEDS['ablation'], FINAL) for g in ABLATE]
PLAN += [('B. Final MIDI, one group left out / one group alone (reference: final MIDI)', only(g).name, SEEDS['ablation'], FINAL) for g in ABLATE]
PLAN += [('C. Audio side, built up (reference: the rung before)', n, SEEDS['ladder'], ref) for n, ref in zip(LADDER, [None] + LADDER[:-1])]
runs = {}
for _, name, seeds, _ in PLAN:
    for s in seeds:
        if s not in runs.setdefault(name, {}):
            runs[name][s] = run(INPUTS[name], seed=s, **hp_of(name))
if FINAL not in runs or any(s not in runs[FINAL] for s in SEEDS['ablation']):
    raise RuntimeError('the final MIDI input has to be run with every ablation seed')

acc_of = lambda name, seeds: np.array([runs[name][s]['test']['acc'] for s in seeds])
rows = []
for group, name, seeds, ref in PLAN:
    acc, f1, val = acc_of(name, seeds), np.array([runs[name][s]['test']['f1'] for s in seeds]), np.array([runs[name][s]['val']['acc'] for s in seeds])
    paired = acc - acc_of(ref, seeds) if ref else np.array([np.nan])
    rows.append(dict(group=group, input=name, numbers_per_step=INPUTS[name].d_in, seeds=len(seeds), test_acc=acc.mean(), sd=acc.std(ddof=1) if len(acc) > 1 else np.nan, test_f1=f1.mean(),
                     val_acc=val.mean(), vs_ref=paired.mean(), worst_seed=paired.min(), ref=ref or ''))
results = pd.DataFrame(rows)
for group, g in results.groupby('group', sort=True):
    print(group)
    print(g.drop(columns='group').round(3).to_string(index=False), '\n')

fig, ax = plt.subplots(figsize=(9, 0.28 * len(results) + 1.5))
labels = [f'{r.input}  ({r.numbers_per_step})' for r in results.itertuples()]
colors = {g: f'C{i}' for i, g in enumerate(sorted(results.group.unique()))}
ax.barh(range(len(results)), results.test_acc, xerr=results.sd.fillna(0), color=[colors[g] for g in results.group], alpha=.85)
ax.set_yticks(range(len(results)), labels, fontsize=8); ax.invert_yaxis()
ax.axvline(.2, color='gray', ls=':', label='chance'); ax.axvline(results.loc[results.input == FINAL, 'test_acc'].iloc[0], color='k', ls='--', lw=1, label=f'final MIDI ({FINAL})')
ax.axvline(results.loc[results.input == 'audio', 'test_acc'].iloc[0], color='C3', ls='--', lw=1, label='audio (60 numbers per frame)')
ax.set(xlabel='test accuracy (mean over seeds, bars = sd); numbers per step in brackets', xlim=(0, 1)); ax.legend(fontsize=8, loc='lower right')
fig.tight_layout(); plt.show()

a4, fin, aud = [results.loc[results.input == n, 'test_acc'].iloc[0] for n in ('midi', FINAL, 'audio')]
print(f'baseline MIDI {a4:.3f} -> final MIDI {fin:.3f} (+{fin - a4:.3f}); audio {aud:.3f}: the final MIDI closes {(fin - a4) / (aud - a4):.0%} of the original gap')


# %% cell
# 8.3  Where does each representation fail? Recall per emotion, and the confusion matrices of the baseline MIDI, the final MIDI and the audio (means over seeds)
SHOW = ['midi', 'midi+bend', FINAL, 'fr-pitch+loud+alpha+mfcc1-4', 'audio']
diag = lambda name: np.mean([confusion_matrix(r['test']['true'], r['test']['pred'], normalize='true').diagonal() for r in runs[name].values()], axis=0)
recall = pd.DataFrame({n: diag(n) for n in SHOW}, index=EMOTIONS)
print('recall per emotion on test (mean over seeds):'); print(recall.round(3).to_string())
print('\nremaining gap to audio, per emotion (audio - final MIDI):'); print((recall['audio'] - recall[FINAL]).round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, name in zip(axes, ['midi', FINAL, 'audio']):
    cm = np.mean([confusion_matrix(r['test']['true'], r['test']['pred'], normalize='true') for r in runs[name].values()], axis=0)
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='white' if cm[i, j] > .5 else 'black')
    ax.set_xticks(range(5), EMOTIONS, rotation=30); ax.set_yticks(range(5), EMOTIONS)
    ax.set(title=f'{name}: acc {np.mean([r["test"]["acc"] for r in runs[name].values()]):.3f}', xlabel='predicted', ylabel='true')
fig.tight_layout(); plt.show()


# %% cell
# 9.1  One table of test-split predictions: the three inputs the analysis compares, each averaged over its seeds (the share of seeds that got each utterance right)
COMPARE = {'MIDI-4': 'midi', 'MIDI-final': FINAL, 'audio': 'audio'}            # label -> input name (8.2)
test_uids = next(iter(runs[FINAL].values()))['test']['uids']
def correct_share(rs):
    return pd.Series(np.mean([(pd.Series(r['test']['pred'], index=r['test']['uids']) == pd.Series(r['test']['true'], index=r['test']['uids'])).reindex(test_uids).to_numpy()
                              for r in rs], axis=0), index=test_uids)
an = manifest_ok.set_index('uid').loc[test_uids, ['speaker', 'emotion', 'dur', 'n_words']].copy()
for label, name in COMPARE.items():
    an[label] = correct_share(list(runs[name].values()))
MODELS = list(COMPARE)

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
    return an.groupby(b, observed=True)[MODELS].mean().assign(n=an.groupby(b, observed=True).size(), mid=an.groupby(b, observed=True)[col].median())
print(an[MODELS].mean().round(3).to_string())


# %% cell
# 9.2  Research question 3a: accuracy against utterance length (quintiles of duration; and of word count)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col in zip(axes, ['dur', 'n_words']):
    t = acc_by_bin(col)
    print(col); print(t.round(3).to_string(), '\n')
    for k in MODELS:
        ax.plot(t.mid, t[k], 'o-', label=k)
    ax.set(xlabel='utterance duration (s)' if col == 'dur' else 'words in the utterance', ylabel='test accuracy (mean over seeds)', title=f'by {col} (quintiles)')
    ax.axhline(.2, color='gray', ls=':'); ax.legend()
fig.tight_layout(); plt.show()


# %% cell
# 9.3  Research question 3b: accuracy against distance from the speaker's neutral prosody (all emotions, then without Neutral, which is near 0 by construction)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (title, sel) in zip(axes, [('all test utterances', an.index), ('without Neutral', an.index[an.emotion != 'Neutral'])]):
    keep = an.loc[sel]
    b = pd.qcut(keep.neutral_dist, 5, duplicates='drop')
    t = keep.groupby(b, observed=True)[MODELS + ['neutral_dist']].agg({**{k: 'mean' for k in MODELS}, 'neutral_dist': 'median'})
    print(title); print(t.round(3).to_string(), '\n')
    for k in MODELS:
        ax.plot(t.neutral_dist, t[k], 'o-', label=k)
    ax.set(xlabel='distance from the speaker\'s neutral prosody (z-units, median of the quintile)', ylabel='test accuracy', title=title)
    ax.axhline(.2, color='gray', ls=':'); ax.legend()
fig.tight_layout(); plt.show()
print('median distance per emotion:'); print(an.groupby('emotion').neutral_dist.median().loc[EMOTIONS].round(2).to_string())


# %% cell
# 9.4  Where does each input fail? Per speaker, per emotion, and which utterances only one input gets right (final MIDI against audio)
print('accuracy per speaker (test):'); print(an.groupby('speaker')[MODELS].mean().round(3).T.to_string(), '\n')
print('accuracy per emotion (test):'); print(an.groupby('emotion')[MODELS].mean().loc[EMOTIONS].round(3).T.to_string(), '\n')
mid_ok, aud_ok = an['MIDI-final'] > .5, an['audio'] > .5
agree = pd.crosstab(mid_ok.map({True: 'MIDI right', False: 'MIDI wrong'}), aud_ok.map({True: 'audio right', False: 'audio wrong'}))
print('utterances (a seed majority counts as right):'); print(agree.to_string(), '\n')
print('only audio right, by emotion (what the final MIDI still loses):'); print(an[~mid_ok & aud_ok].emotion.value_counts().reindex(EMOTIONS, fill_value=0).to_string())
print('only MIDI right, by emotion:'); print(an[mid_ok & ~aud_ok].emotion.value_counts().reindex(EMOTIONS, fill_value=0).to_string())
