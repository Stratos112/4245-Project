# Source of the pitch-bend cells in emotion_classification_gpu.ipynb: 5.3b (after 5.3), 5.4 and 5.5 (rewritten to play / draw the bend), 8.4 (after 8.3).
# Cells are separated by "# %% cell", in the order 5.3b, 5.4, 5.5, 8.4.
# Nothing in 5.1-5.6 or 7.x changes, so every run already cached in data/full/runs stays valid.

# %% cell
# 5.3b  Pitch bend: how the pitch moves inside a word (still one note per word, two more numbers per note)
BEND_MAX_DEV = 8                     # frames more than 8 semitones from the word's median pitch are octave errors, not speech: left out of the contour
BEND_COLS = ['bend', 'arch']


def bend_table(name, uids):
    """From tracker `name`'s frame track, per word (same rows as word_table): has_pitch (the tracker gives this word a pitch at all),
    bend = pitch at the end of the word minus at the start, arch = middle minus the average of the two ends (both in semitones).
    Start / middle / end are the medians of the first / middle / last third of the word's voiced frames."""
    T, R = tracks(name, uids), tracks('rms', uids)
    f0 = np.where(voiced_mask(T, R), T['f0'], np.nan)
    sub = WORDS0[WORDS0.uid.isin(set(uids))]
    uix = np.searchsorted(np.array(uids), sub.uid.values)
    off = T['off']
    end = off[uix + 1]
    a = np.minimum(off[uix] + sub.i0.values, end)
    b = np.minimum(off[uix] + sub.i1.values, end)
    has, bend, arch = np.zeros(len(sub), bool), np.full(len(sub), np.nan), np.full(len(sub), np.nan)
    for i in range(len(sub)):
        seg = f0[a[i]:b[i]]
        seg = seg[~np.isnan(seg)]
        if len(seg) < MIN_VOICED:
            continue
        has[i] = True
        st = 12 * np.log2(seg / np.median(seg))
        st = st[np.abs(st) <= BEND_MAX_DEV]
        if len(st) < MIN_VOICED:
            continue
        k = max(1, len(st) // 3)
        mid0 = (len(st) - k) // 2
        s0, s1, s2 = np.median(st[:k]), np.median(st[mid0:mid0 + k]), np.median(st[-k:])
        bend[i], arch[i] = s2 - s0, s1 - (s0 + s2) / 2
    return sub[['uid', 'word_idx']].assign(has_pitch=has, bend=bend, arch=arch).reset_index(drop=True)


_bt = [bend_table(n, ALL_UIDS) for n in parts(WINNER)]               # the winner is a hybrid: pYIN's frames where pYIN gave the word a pitch, else YIN's
bend_df = _bt[0][['uid', 'word_idx']].copy()
for c in BEND_COLS:
    bend_df[c] = np.where(_bt[0].has_pitch, _bt[0][c], _bt[1][c]) if len(_bt) == 2 else _bt[0][c]
bend_df['from'] = np.where(_bt[0].has_pitch, parts(WINNER)[0], parts(WINNER)[1]) if len(_bt) == 2 else parts(WINNER)[0]

wb = words[['uid', 'word_idx', 'emotion', 'split', 'speaker']].merge(bend_df, on=['uid', 'word_idx'], how='left', validate='one_to_one')
assert (wb.uid.values == notes.uid.values).all() and (wb.word_idx.values == notes.word_idx.values).all()    # same rows, same order as the notes
wb['last'] = wb.word_idx == wb.groupby('uid').word_idx.transform('max')

notes = notes.assign(bend=wb.bend.to_numpy(), arch=wb.arch.to_numpy())                    # the sample .mid files (5.4) and the piano rolls (5.5) read these; the model's `sequences` (5.6) do not change
bend_raw = {u: g[BEND_COLS].to_numpy(dtype=np.float32) for u, g in wb.groupby('uid')}     # uid -> (n_words, 2), NaN where a word has no usable contour
print(f'{wb.bend.notna().mean():.1%} of words have a bend ({wb["from"].value_counts(normalize=True).round(3).to_dict()} of words use each tracker); '
      f'the rest are set to the training mean (0 after normalizing)')
print('bend percentiles (semitones):', wb.bend.quantile([.01, .05, .25, .5, .75, .95, .99]).round(2).to_dict())
print('\nmean bend / arch by emotion (train words; + = pitch rises through the word), all words and the last word of each utterance:')
trw = wb[wb.split == 'train']
print(pd.concat([trw.groupby('emotion')[BEND_COLS].mean(), trw[trw['last']].groupby('emotion')[BEND_COLS].mean().add_prefix('last_'),
                 trw.groupby('emotion').bend.std().rename('bend_sd')], axis=1).loc[EMOTIONS].round(2))


# %% cell
# 5.4  Write .mid files (same sentence, five emotions, with the pitch bend) and listen: the original recording, then the MIDI
BEND_RANGE = 12                      # semitones the pitch-bend wheel spans in each direction (set in the file with RPN 0; players that ignore it assume +-2, which makes the bends 6x too small)


def note_contour(r):
    """(start, middle, end) pitch offsets in semitones around the note's pitch, exactly what the model gets: bend = end - start, arch = middle - the ends' average."""
    b, a = (0.0, 0.0) if pd.isna(r.bend) else (r.bend, r.arch)
    return -b / 2, a, b / 2


def utterance_to_midi(n, grid_ms=GRID_MS, bend=True):
    """n: the notes of one utterance. Tempo is fixed at 120 bpm, so seconds in the file are real seconds.
    bend=True adds a pitch-bend event every 20 ms along the note's contour (start -> middle -> end, straight lines)."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(program=52)                                # choir aahs: a sustained, voice-like timbre
    if bend:
        for number, value in ((101, 0), (100, 0), (6, BEND_RANGE), (38, 0)):  # RPN 0 (pitch-bend sensitivity) = BEND_RANGE semitones
            inst.control_changes.append(pretty_midi.ControlChange(number, value, 0))
    for r in n.itertuples():
        start, end = r.on * grid_ms / 1000, (r.on + r.dur) * grid_ms / 1000
        inst.notes.append(pretty_midi.Note(velocity=int(r.vel), pitch=int(r.pitch), start=start, end=end))
        if bend:                                                             # MIDI bends are steps, so a glide is a dense run of small steps (one every 20 ms)
            for t in np.arange(start, end - 0.005, 0.02):
                st = np.interp(t, [start, (start + end) / 2, end], note_contour(r))
                inst.pitch_bends.append(pretty_midi.PitchBend(int(np.clip(round(st / BEND_RANGE * 8192), -8192, 8191)), float(t)))
    pm.instruments.append(inst)
    return pm


def synth_sine(n, bend=True, fs=22050, grid_ms=GRID_MS):
    """Plain sine-wave playback that follows the same contour smoothly (pretty_midi's own synthesizer assumes a +-2 semitone wheel and steps instead of gliding)."""
    out = np.zeros(int((n.on.iloc[-1] + n.dur.iloc[-1]) * grid_ms / 1000 * fs) + fs // 5)
    for r in n.itertuples():
        t0, t1 = r.on * grid_ms / 1000, (r.on + r.dur) * grid_ms / 1000
        i0, i1 = int(t0 * fs), int(t1 * fs)
        t = np.arange(i0, i1) / fs
        st = np.interp(t, [t0, (t0 + t1) / 2, t1], note_contour(r)) if bend else 0.0
        phase = 2 * np.pi * np.cumsum(440 * 2 ** ((r.pitch + st - 69) / 12)) / fs
        fade = np.minimum(1, np.minimum(t - t0, t1 - t) / 0.01)                # 10 ms in and out, so notes do not click
        out[i0:i1] += 0.3 * r.vel / 127 * fade * np.sin(phase)
    return out


MIDI_DIR = Path('data/full/midi_examples')
MIDI_DIR.mkdir(parents=True, exist_ok=True)
spk = '0011'
sentence = manifest_ok.loc[manifest_ok.uid == '0011_000001', 'text'].iloc[0]
same = manifest_ok[(manifest_ok.speaker == spk) & (manifest_ok.text == sentence)].set_index('emotion').loc[EMOTIONS]
notes_by_uid = {u: g for u, g in notes.groupby('uid')}
for emo, r in same.iterrows():
    n = notes_by_uid[r.uid]
    utterance_to_midi(n).write(str(MIDI_DIR / f'{r.uid}_{emo}.mid'))
    print(emo, r.uid)
    wav, wav_sr = sf.read(r.path)
    print('  recording')
    display(Audio(wav, rate=wav_sr))
    print('  MIDI (sine-wave playback, with the bend)')
    display(Audio(synth_sine(n), rate=22050))


# %% cell
# 5.5  Piano rolls of those five (pitch = height, length = duration, darkness = velocity, black line = the pitch bend)
fig, axes = plt.subplots(len(EMOTIONS), 1, figsize=(10, 9), sharex=True, sharey=True)
for ax, (emo, r) in zip(axes, same.iterrows()):
    for n in notes_by_uid[r.uid].itertuples():
        t0, t1 = n.on * GRID_MS / 1000, (n.on + n.dur) * GRID_MS / 1000
        ax.broken_barh([(t0, t1 - t0)], (n.pitch - .4, .8), color='C0', alpha=.25 + .75 * n.vel / 127, hatch='//' if n.pitch_filled else None)
        ax.plot([t0, (t0 + t1) / 2, t1], [n.pitch + s for s in note_contour(n)], color='k', lw=1.3)
    ax.set(ylabel=emo)
    ax.grid(axis='y', alpha=.3)
axes[-1].set_xlabel('seconds')
fig.suptitle(f'"{sentence}"   (speaker {spk}; hatched = pitch borrowed from a neighbour; black line = bend, start / middle / end of each word)', y=0.995)
fig.tight_layout()
plt.show()


# %% cell
# 8.4  Pitch bend: does the contour inside a word add to the MIDI? (same hyperparameters and the same seeds as 8.2, so the comparison is paired)
_bt_train = np.concatenate([bend_raw[u] for u in manifest_ok.loc[manifest_ok.split == 'train', 'uid']])
B_MEAN, B_STD = np.nanmean(_bt_train, axis=0), np.nanstd(_bt_train, axis=0)                  # training words only, like every other normalization
bend_x = {u: np.nan_to_num((r - B_MEAN) / B_STD, nan=0.0).astype(np.float32) for u, r in bend_raw.items()}
_bend_fp = hashlib.md5(_midi_fp.encode() + b''.join(bend_x[u].tobytes() for u in sorted(bend_x))).hexdigest()[:10]


def bend_input(cols=(0, 1, 2, 3), bend=True):
    """The MIDI columns `cols` (indices into MIDI_COLS) with the two bend columns appended (bend=False: the plain 7.1 input)."""
    cols = list(cols)
    if not bend:
        return midi_input(cols)
    name = 'bend' if not cols else ('midi' if cols == [0, 1, 2, 3] else 'midi-' + '+'.join(MIDI_COLS[c] for c in cols)) + '+bend'
    return SeqInput(name, 'midi', lambda u: np.concatenate([midi_x[u][:, cols], bend_x[u]], axis=1), lambda u: len(midi_x[u]), len(cols) + 2, _bend_fp)


BEND_VARIANTS = {                     # label -> input
    'all four (8.2)': midi_input(),
    'all four + bend': bend_input(),
    'pitch only': midi_input([0]),
    'pitch + bend': bend_input([0]),
    'bend only': bend_input([]),
}
bend_runs = {label: seed_runs['midi'] if label == 'all four (8.2)' else [run(inp, seed=s, **BEST_HP['midi']) for s in SEEDS['midi']]
             for label, inp in BEND_VARIANTS.items()}
base_acc = np.array([r['test']['acc'] for r in bend_runs['all four (8.2)']])
rows = []
for label, rs in bend_runs.items():
    acc, f1 = np.array([r['test']['acc'] for r in rs]), np.array([r['test']['f1'] for r in rs])
    rows.append(dict(variant=label, numbers_per_note=BEND_VARIANTS[label].d_in, test_acc=acc.mean(), acc_sd=acc.std(ddof=1), test_f1=f1.mean(),
                     val_acc=np.mean([r['val']['acc'] for r in rs]), vs_all_four=acc.mean() - base_acc.mean()))
bend_tab = pd.DataFrame(rows).set_index('variant')
print(f'{len(SEEDS["midi"])} seeds each, hidden {BEST_HP["midi"]["hidden"]}, layers {BEST_HP["midi"]["layers"]}; audio for scale: {np.mean([r["test"]["acc"] for r in seed_runs["audio"]]):.3f}')
print(bend_tab.round(3).to_string())
d = np.array([r['test']['acc'] for r in bend_runs['all four + bend']]) - base_acc
print(f'\nall four + bend minus all four, same seed: mean {d.mean():+.3f}, per seed {np.round(d, 3).tolist()}')

recall_b = pd.DataFrame({'all four': np.mean([confusion_matrix(r['test']['true'], r['test']['pred'], normalize='true').diagonal() for r in bend_runs['all four (8.2)']], axis=0),
                         '+ bend': np.mean([confusion_matrix(r['test']['true'], r['test']['pred'], normalize='true').diagonal() for r in bend_runs['all four + bend']], axis=0),
                         'audio': np.mean([confusion_matrix(r['test']['true'], r['test']['pred'], normalize='true').diagonal() for r in seed_runs['audio']], axis=0)}, index=EMOTIONS)
recall_b['bend gain'] = recall_b['+ bend'] - recall_b['all four']
print('\nper-emotion recall on test (mean over seeds):')
print(recall_b.round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (title, rs) in zip(axes, [('MIDI (all four)', bend_runs['all four (8.2)']), ('MIDI + bend', bend_runs['all four + bend'])]):
    cm = np.mean([confusion_matrix(r['test']['true'], r['test']['pred'], normalize='true') for r in rs], axis=0)     # mean over seeds
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='white' if cm[i, j] > .5 else 'black')
    ax.set_xticks(range(5), EMOTIONS, rotation=30); ax.set_yticks(range(5), EMOTIONS)
    ax.set(title=f'{title}: acc {np.mean([r["test"]["acc"] for r in rs]):.3f}', xlabel='predicted', ylabel='true')
fig.tight_layout(); plt.show()
