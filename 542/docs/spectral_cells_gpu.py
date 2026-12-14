# Source of the spectral-balance / loudness-contour cells in emotion_classification_gpu.ipynb: 6.4 and 6.5 (after 6.3), 8.5 (after 8.4).
# Cells are separated by "# %% cell", in the order 6.4, 6.5, 8.5. They need 5.3b (bend), 6.1-6.2 (audio features) and 8.4.

# %% cell
# 6.4  Per word: spectral balance and loudness contour (what the MIDI still lacks, expressed as MIDI controllers: CC 74 filter cutoff / brightness, CC 11 expression)
ALPHA_LO, ALPHA_HI = (50, 1000), (1000, 5000)                      # Hz. The "alpha ratio" of Eyben et al. (GeMAPS): energy above 1 kHz against energy below it. Pressed / tense voices put more energy up high, breathy / soft ones less
_fb = MEL_FB.cpu().numpy()
_centre = (_fb * (np.arange(_fb.shape[1]) * SR / N_FFT)).sum(1) / _fb.sum(1)                          # centre frequency of each of the 40 mel bands
LO_BANDS, HI_BANDS = np.flatnonzero((_centre >= ALPHA_LO[0]) & (_centre < ALPHA_LO[1])), np.flatnonzero((_centre >= ALPHA_HI[0]) & (_centre <= ALPHA_HI[1]))
print(f'alpha ratio: {len(HI_BANDS)} mel bands between {ALPHA_HI[0]} and {ALPHA_HI[1]} Hz over {len(LO_BANDS)} bands between {ALPHA_LO[0]} and {ALPHA_LO[1]} Hz')
SPEC_COLS = ['tilt', 'lbend', 'larch']


def alpha_frames(x):
    """(frames, 40) log-mel dB -> (frames,) dB: 10 log10(energy in the high bands / energy in the low bands)."""
    p = 10 ** (x.astype(np.float32) / 10)
    return 10 * np.log10((p[:, HI_BANDS].sum(1) + 1e-12) / (p[:, LO_BANDS].sum(1) + 1e-12))


_R = tracks('rms', ALL_UIDS)
alpha = np.concatenate([alpha_frames(audio_feats[u][:, :N_MELS]) for u in ALL_UIDS])                    # one value per 10 ms frame, same frame order as the pitch tracks
assert len(alpha) == _R['off'][-1], (len(alpha), _R['off'][-1])


def spectral_table(name, uids):
    """Per word (same rows as word_table), from tracker `name`'s voicing: has_pitch; tilt = median alpha ratio over the word's voiced frames (needs MIN_VOICED of them;
    voiced frames only, because fricatives would otherwise dominate the high bands); lbend / larch = the loudness contour: end minus start of the word, and middle minus the
    ends' average, in dB (medians of the first / middle / last third of all the word's frames)."""
    T = tracks(name, uids)
    voiced = voiced_mask(T, _R)
    sub = WORDS0[WORDS0.uid.isin(set(uids))]
    uix = np.searchsorted(np.array(uids), sub.uid.values)
    off = T['off']
    end = off[uix + 1]
    a = np.minimum(off[uix] + sub.i0.values, end)
    b = np.minimum(off[uix] + sub.i1.values, end)
    has, tilt, lbend, larch = np.zeros(len(sub), bool), np.full(len(sub), np.nan), np.full(len(sub), np.nan), np.full(len(sub), np.nan)
    for i in range(len(sub)):
        v = voiced[a[i]:b[i]]
        if v.sum() >= MIN_VOICED:
            has[i], tilt[i] = True, np.median(alpha[a[i]:b[i]][v])
        db = _R['db'][a[i]:b[i]].astype(np.float64)
        if len(db) >= 3:
            k = max(1, len(db) // 3)
            mid0 = (len(db) - k) // 2
            s0, s1, s2 = np.median(db[:k]), np.median(db[mid0:mid0 + k]), np.median(db[-k:])
            lbend[i], larch[i] = np.clip(s2 - s0, -20, 20), np.clip(s1 - (s0 + s2) / 2, -20, 20)
    return sub[['uid', 'word_idx']].assign(has_pitch=has, tilt=tilt, lbend=lbend, larch=larch).reset_index(drop=True)


_st = [spectral_table(n, ALL_UIDS) for n in parts(WINNER)]            # the same tracker as the word's pitch (and bend): pYIN where it gave a pitch, else YIN
spec_df = _st[0][['uid', 'word_idx']].copy()
for c in SPEC_COLS:
    spec_df[c] = np.where(_st[0].has_pitch, _st[0][c], _st[1][c]) if len(_st) == 2 and c == 'tilt' else _st[0][c]      # loudness contour does not depend on voicing

ws = words[['uid', 'word_idx', 'emotion', 'split', 'speaker']].merge(spec_df, on=['uid', 'word_idx'], how='left', validate='one_to_one')
assert (ws.uid.values == notes.uid.values).all() and (ws.word_idx.values == notes.word_idx.values).all()
ws['tilt'] = ws.tilt - ws.groupby('speaker').tilt.transform(lambda s: s[ws.loc[s.index, 'split'] == 'train'].median())     # relative to each speaker's own training median, label-free, like pitch and loudness
ws['last'] = ws.word_idx == ws.groupby('uid').word_idx.transform('max')
notes = notes.assign(tilt=ws.tilt.to_numpy(), lbend=ws.lbend.to_numpy(), larch=ws.larch.to_numpy())
spec_raw = {u: g[SPEC_COLS].to_numpy(dtype=np.float32) for u, g in ws.groupby('uid')}               # uid -> (n_words, 3), NaN where unavailable

print(f'words with a spectral balance: {ws.tilt.notna().mean():.1%}; with a loudness contour: {ws.lbend.notna().mean():.1%} (the rest get the training mean)')
trs = ws[ws.split == 'train']
print('\nmean by emotion (train words). tilt: dB relative to the speaker, + = more high-frequency energy; lbend: dB from start to end of the word; "last" = last word of the utterance')
print(pd.concat([trs.groupby('emotion')[SPEC_COLS].mean(), trs[trs['last']].groupby('emotion')[['lbend']].mean().add_prefix('last_'),
                 trs.groupby('emotion').tilt.std().rename('tilt_sd')], axis=1).loc[EMOTIONS].round(2))


# %% cell
# 6.5  The same five sentences with the new controllers: pitch bend + CC 74 (filter cutoff = spectral balance) + CC 11 (expression = loudness contour)
# Written to data/full/midi_examples/*_full.mid, and played here through a synthesizer that obeys the controllers: a harmonic-rich tone (a plain sine has no overtones, so a
# filter would change nothing) with a low-pass filter set by CC 74 and a volume set by CC 11. A sampler / synth that maps CC 74 and CC 11 the same way will sound similar.
t_lo, t_hi = notes.loc[notes.split == 'train', 'tilt'].quantile([.02, .98])


def cutoff_cc(tilt):
    """Spectral balance -> CC 74 value: the 2nd-98th percentile of training words fills 20..120, like velocity. No measurement: 64, the middle."""
    return 64 if pd.isna(tilt) else int(np.clip(round(20 + 100 * (tilt - t_lo) / (t_hi - t_lo)), 1, 127))


def loudness_db(r):
    """(start, middle, end) loudness of the word in dB relative to its loudest point (so <= 0): the same lbend / larch the model gets."""
    l_b, l_a = (0.0, 0.0) if pd.isna(r.lbend) else (r.lbend, r.larch)
    s = np.array([-l_b / 2, l_a, l_b / 2])
    return s - s.max()


def utterance_to_midi_full(n):
    pm = utterance_to_midi(n, bend=True)                                  # notes + pitch bend (5.4)
    inst = pm.instruments[0]
    for r in n.itertuples():
        start, end = r.on * GRID_MS / 1000, (r.on + r.dur) * GRID_MS / 1000
        inst.control_changes.append(pretty_midi.ControlChange(74, cutoff_cc(r.tilt), start))
        for t in np.arange(start, end - 0.005, 0.02):                         # 127 = the loudest point of the word (GM: gain in dB = 40 log10(CC 11 / 127))
            db = np.interp(t, [start, (start + end) / 2, end], loudness_db(r))
            inst.control_changes.append(pretty_midi.ControlChange(11, int(np.clip(round(127 * 10 ** (db / 40)), 1, 127)), float(t)))
    return pm


def synth_voice(n, controllers=True, fs=22050, grid_ms=GRID_MS, harmonics=24):
    """Tone with overtones (amplitude 1/k for harmonic k, like a sawtooth) following the note, velocity and pitch bend. controllers=True adds what CC 74 and CC 11 ask for:
    a 2-pole low-pass at 300 Hz * 2 ** (5 * (CC74 - 1) / 127) (CC 20 is about 500 Hz, CC 120 about 8 kHz), and the loudness contour as gain. The output is scaled to the same peak either way."""
    out = np.zeros(int((n.on.iloc[-1] + n.dur.iloc[-1]) * grid_ms / 1000 * fs) + fs // 5)
    for r in n.itertuples():
        t0, t1 = r.on * grid_ms / 1000, (r.on + r.dur) * grid_ms / 1000
        i0, i1 = int(t0 * fs), int(t1 * fs)
        t = np.arange(i0, i1) / fs
        st = np.interp(t, [t0, (t0 + t1) / 2, t1], note_contour(r))
        f0 = 440 * 2 ** ((r.pitch + st - 69) / 12)
        phase = 2 * np.pi * np.cumsum(f0) / fs
        fc = 300 * 2 ** (5 * (cutoff_cc(r.tilt) - 1) / 127)
        gain = 10 ** (np.interp(t, [t0, (t0 + t1) / 2, t1], loudness_db(r)) / 20) if controllers else 1.0
        tone = np.zeros(len(t))
        for k in range(1, harmonics + 1):
            fk = k * f0
            h = np.where(fk < fs / 2, 1 / k, 0.0)
            if controllers:
                h = h / np.sqrt(1 + (fk / fc) ** 4)                           # magnitude of a 2-pole Butterworth low-pass
            tone += h * np.sin(k * phase)
        fade = np.minimum(1, np.minimum(t - t0, t1 - t) / 0.01)               # 10 ms in and out, so notes do not click
        out[i0:i1] += r.vel / 127 * fade * gain * tone
    return 0.5 * out / max(np.abs(out).max(), 1e-9)


notes_by_uid_full = {u: g for u, g in notes.groupby('uid')}
for emo, r in same.iterrows():
    n = notes_by_uid_full[r.uid]
    pm = utterance_to_midi_full(n)
    pm.write(str(MIDI_DIR / f'{r.uid}_{emo}_full.mid'))
    print(f'{emo}: cutoff (CC 74) per word {[cutoff_cc(x) for x in n.tilt]}')
    wav, wav_sr = sf.read(r.path)
    print('  recording')
    display(Audio(wav, rate=wav_sr))
    print('  MIDI: pitch, duration, rest, velocity, bend')
    display(Audio(synth_voice(n, controllers=False), rate=22050))
    print('  MIDI + cutoff (CC 74) + loudness contour (CC 11)')
    display(Audio(synth_voice(n), rate=22050))


# %% cell
# 8.5  Spectral balance and loudness contour on top of the bend (same hyperparameters and seeds as 8.2 / 8.4, so the comparisons are paired)
_s_train = np.concatenate([spec_raw[u] for u in manifest_ok.loc[manifest_ok.split == 'train', 'uid']])
S_MEAN, S_STD = np.nanmean(_s_train, axis=0), np.nanstd(_s_train, axis=0)                              # training words only
spec_x = {u: np.nan_to_num((r - S_MEAN) / S_STD, nan=0.0).astype(np.float32) for u, r in spec_raw.items()}
_spec_fp = hashlib.md5(_bend_fp.encode() + b''.join(spec_x[u].tobytes() for u in sorted(spec_x))).hexdigest()[:10]


def spec_input(extra):
    """All four MIDI columns + bend + the chosen columns of SPEC_COLS (indices)."""
    extra = list(extra)
    return SeqInput('midi+bend+' + '+'.join(SPEC_COLS[i] for i in extra), 'midi',
                    lambda u: np.concatenate([midi_x[u], bend_x[u], spec_x[u][:, extra]], axis=1), lambda u: len(midi_x[u]), 6 + len(extra), _spec_fp)


SPEC_VARIANTS = {
    'all four + bend (8.4)': bend_input(),
    '+ loudness contour': spec_input([1, 2]),
    '+ spectral balance': spec_input([0]),
    '+ both': spec_input([0, 1, 2]),
}
spec_runs = {label: bend_runs['all four + bend'] if label.endswith('(8.4)') else [run(inp, seed=s, **BEST_HP['midi']) for s in SEEDS['midi']]
             for label, inp in SPEC_VARIANTS.items()}
ref_acc = np.array([r['test']['acc'] for r in spec_runs['all four + bend (8.4)']])
rows = []
for label, rs in spec_runs.items():
    acc, f1 = np.array([r['test']['acc'] for r in rs]), np.array([r['test']['f1'] for r in rs])
    rows.append(dict(variant=label, numbers_per_note=SPEC_VARIANTS[label].d_in, test_acc=acc.mean(), acc_sd=acc.std(ddof=1), test_f1=f1.mean(),
                     val_acc=np.mean([r['val']['acc'] for r in rs]), vs_bend=acc.mean() - ref_acc.mean(), min_paired_gain=(acc - ref_acc).min()))
spec_tab = pd.DataFrame(rows).set_index('variant')
audio_acc = np.mean([r['test']['acc'] for r in seed_runs['audio']])
print(f'{len(SEEDS["midi"])} seeds each, hidden {BEST_HP["midi"]["hidden"]}, layers {BEST_HP["midi"]["layers"]}; audio for scale: {audio_acc:.3f}')
print(spec_tab.round(3).to_string())
print(f'\nshare of the remaining gap to audio closed by "+ both": {(spec_tab.loc["+ both", "test_acc"] - spec_tab.iloc[0].test_acc) / (audio_acc - spec_tab.iloc[0].test_acc):.0%}')

diag = lambda rs: np.mean([confusion_matrix(r['test']['true'], r['test']['pred'], normalize='true').diagonal() for r in rs], axis=0)
recall_s = pd.DataFrame({label: diag(rs) for label, rs in spec_runs.items()}, index=EMOTIONS)
recall_s['audio'] = diag(seed_runs['audio'])
print('\nper-emotion recall on test (mean over seeds):')
print(recall_s.round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (title, rs) in zip(axes, [('MIDI + bend', spec_runs['all four + bend (8.4)']), ('MIDI + bend + spectral balance + loudness contour', spec_runs['+ both'])]):
    cm = np.mean([confusion_matrix(r['test']['true'], r['test']['pred'], normalize='true') for r in rs], axis=0)
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='white' if cm[i, j] > .5 else 'black')
    ax.set_xticks(range(5), EMOTIONS, rotation=30); ax.set_yticks(range(5), EMOTIONS)
    ax.set(title=f'{title}: acc {np.mean([r["test"]["acc"] for r in rs]):.3f}', xlabel='predicted', ylabel='true')
fig.tight_layout(); plt.show()
