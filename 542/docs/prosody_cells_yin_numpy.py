# Draft code cells for notebook section 4 (Prosody Extraction). One `# %%` block = one notebook cell.
# Code only: the markdown prose is yours. Assumes the notebook's earlier cells have run
# (np, pd, plt, librosa, sf, tqdm, Path, DATA_ROOT, SR, EMOTIONS, SPEAKERS, manifest with its `split` column).

# %% 4.1  MFA word times for all 17,500 utterances; drop utterances MFA failed on
mfa = pd.concat([pd.read_csv(f'data/full/mfa/{spk}.csv') for spk in SPEAKERS], ignore_index=True)

failed = sorted(mfa.loc[mfa.start_ms.isna() | mfa.end_ms.isna(), 'uid'].unique())   # MFA wrote the words but no times
print('MFA failed on', failed)
print(manifest.loc[manifest.uid.isin(failed), ['uid', 'speaker', 'emotion', 'split', 'text']].to_string(index=False))

mfa = mfa[~mfa.uid.isin(failed)].reset_index(drop=True)
manifest_ok = manifest[~manifest.uid.isin(failed)].reset_index(drop=True)     # every later step uses this one

assert set(mfa.uid) == set(manifest_ok.uid)
assert (mfa.groupby('uid').size() == manifest_ok.set_index('uid').n_words.reindex(mfa.uid.unique())).all()
assert (mfa.end_ms > mfa.start_ms).all()
by_uid = {u: g for u, g in mfa.groupby('uid')}                                 # one small frame per utterance
print(f'{len(manifest_ok)} utterances, {len(mfa)} words')


# %% 4.2  YIN (numpy). librosa.yin would do, but it is numba-jitted and returns no voicing information
HOP = SR // 100                      # 10 ms hop = MFA's time grid; frame i is centred on i * 10 ms
FRAME = 1024                         # 64 ms: room for two periods of the lowest pitch (60 Hz -> 267 samples)
F_MIN, F_MAX = 60, 600               # Hz
YIN_THRESH = 0.15                    # absolute threshold on the normalized difference (the YIN paper uses 0.1-0.15)
MIN_VOICED = 3                       # a word needs >= 3 voiced frames (30 ms) to get a pitch
VOICED_AP = 0.25                     # a frame counts as voiced if its best dip is below this
SILENCE_DB = 40                      # ... and it is within this many dB of the utterance's loudest frame


def yin_track(y, sr=SR):
    """Return per-frame (f0_hz with NaN where unvoiced, aperiodicity, rms_db), all on the 10 ms grid."""
    y = np.pad(y.astype(np.float64), FRAME // 2, mode='reflect')
    x = np.lib.stride_tricks.sliding_window_view(y, FRAME)[::HOP]          # (n_frames, FRAME)
    t_min, t_max = int(sr / F_MAX), int(sr / F_MIN)
    W = FRAME - t_max                                                       # integration window

    # difference function d(tau) = sum_j (x_j - x_{j+tau})^2 = E(0..W) + E(tau..tau+W) - 2 * cross-correlation
    n_fft = 2 * FRAME
    cross = np.fft.irfft(np.conj(np.fft.rfft(x[:, :W], n_fft)) * np.fft.rfft(x, n_fft), n_fft)[:, :t_max + 1]
    energy = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x ** 2, axis=1)], axis=1)
    tau = np.arange(t_max + 1)
    d = energy[:, [W]] + (energy[:, W + tau] - energy[:, tau]) - 2 * cross

    # cumulative mean normalized difference: d'(tau) = d(tau) * tau / sum_{j<=tau} d(j)
    d[:, 0] = 0
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * tau[1:] / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)

    # first dip under the threshold (then slide down to its minimum); if there is none, the deepest dip
    seg = cmnd[:, t_min:t_max]
    below = seg < YIN_THRESH
    pick = np.where(below.any(1), below.argmax(1), seg.argmin(1)) + t_min
    rows = np.arange(len(x))
    for _ in range(t_max):
        step = (pick + 1 < t_max) & (cmnd[rows, np.minimum(pick + 1, t_max)] < cmnd[rows, pick]) & (cmnd[rows, pick] < YIN_THRESH)
        if not step.any():
            break
        pick = pick + step

    # parabolic interpolation around the dip for sub-sample period
    a, b, c = cmnd[rows, pick - 1], cmnd[rows, pick], cmnd[rows, np.minimum(pick + 1, t_max)]
    denom = a - 2 * b + c
    shift = np.where(np.abs(denom) > 1e-12, 0.5 * (a - c) / denom, 0)
    f0 = sr / (pick + np.clip(shift, -1, 1))
    ap = cmnd[rows, pick]

    # energy on a 25 ms window, same frame centres
    mid = x.shape[1] // 2                                                   # the 400 samples around each frame centre
    rms = np.sqrt(np.mean(x[:, mid - 200: mid + 200] ** 2, axis=1))
    rms_db = 20 * np.log10(np.maximum(rms, 1e-8))

    voiced = (ap < VOICED_AP) & (rms_db > rms_db.max() - SILENCE_DB)
    return np.where(voiced, f0, np.nan), ap, rms_db


# %% 4.3  One word -> one row of features (pitch, duration, preceding pause, energy)
def word_features(words, f0, rms_db):
    """words: the MFA rows of one utterance (word_idx order). f0 / rms_db: frame tracks from yin_track."""
    out = []
    first = words.start_ms.iloc[0]
    prev_end = first
    for w in words.itertuples():
        i0, i1 = int(round(w.start_ms / 10)), int(round(w.end_ms / 10))
        i1 = max(i1, i0 + 1)                                              # a word always covers at least one frame
        seg_f0, seg_db = f0[i0:i1], rms_db[i0:i1]
        voiced = seg_f0[~np.isnan(seg_f0)]
        out.append(dict(
            uid=w.uid, word_idx=w.word_idx, word=w.word,
            onset_ms=w.start_ms - first,                                  # time since the first word started
            dur_ms=w.end_ms - w.start_ms,
            gap_before_ms=w.start_ms - prev_end,                          # silence since the previous word ended
            n_frames=len(seg_f0), n_voiced=len(voiced),
            f0_hz=np.median(voiced) if len(voiced) >= MIN_VOICED else np.nan,   # NaN: too little voiced signal to trust
            rms_db=10 * np.log10(np.mean(10 ** (seg_db / 10))) if len(seg_db) else np.nan,   # mean power, back in dB
        ))
        prev_end = w.end_ms
    return out





# %% 4.4  Look at five emotions saying the same sentence (speaker 0011)
spk = '0011'
sentence = manifest_ok[(manifest_ok.speaker == spk) & (manifest_ok.uid == '0011_000001')].text.iloc[0]
same = manifest_ok[(manifest_ok.speaker == spk) & (manifest_ok.text == sentence)].set_index('emotion').loc[EMOTIONS]

fig, axes = plt.subplots(len(EMOTIONS), 1, figsize=(11, 11), sharex=True)
for ax, (emo, r) in zip(axes, same.iterrows()):
    y, _ = sf.read(r.path)
    f0, ap, db = yin_track(y)
    t = np.arange(len(f0)) * 0.01
    ax.plot(t, f0, '.', ms=3, color='C0')
    ax.set(ylim=(50, 450), ylabel=f'{emo}\nF0 (Hz)')
    ax2 = ax.twinx()
    ax2.plot(t, db, color='C1', lw=1, alpha=.7)
    ax2.set(ylim=(-80, 0), ylabel='RMS (dB)')
    for w in mfa[mfa.uid == r.uid].itertuples():
        ax.axvspan(w.start_ms / 1000, w.end_ms / 1000, color='gray', alpha=.12 if w.word_idx % 2 else .22)
        ax.text((w.start_ms + w.end_ms) / 2000, 430, w.word, ha='center', va='top', fontsize=8)
axes[-1].set_xlabel('seconds')
fig.suptitle(f'"{sentence}"   (speaker {spk})', y=0.995)
fig.tight_layout()
plt.show()


# %% 4.5  Time it on a small batch before the full run
import time
sample = manifest_ok.sample(50, random_state=SEED)
t0 = time.perf_counter()
for r in sample.itertuples():
    y, _ = sf.read(r.path)
    f0, ap, db = yin_track(y)
    word_features(by_uid[r.uid], f0, db)
per_utt = (time.perf_counter() - t0) / len(sample)
print(f'{per_utt * 1000:.0f} ms per utterance -> about {per_utt * len(manifest_ok) / 60:.1f} min for all {len(manifest_ok)}')


# %% 4.6  Full extraction, cached one file per speaker (delete data/full/prosody/ to redo)
PROSODY_DIR = Path('data/full/prosody')
PROSODY_DIR.mkdir(parents=True, exist_ok=True)

for spk in tqdm(SPEAKERS, desc='speakers'):
    cache = PROSODY_DIR / f'{spk}.csv'
    if cache.exists():
        continue
    rows = []
    for r in manifest_ok[manifest_ok.speaker == spk].itertuples():
        y, _ = sf.read(r.path)
        f0, ap, db = yin_track(y)
        rows += word_features(by_uid[r.uid], f0, db)
    pd.DataFrame(rows).to_csv(cache, index=False)

words = pd.concat([pd.read_csv(PROSODY_DIR / f'{spk}.csv', keep_default_na=False, na_values=['']) for spk in SPEAKERS],
                  ignore_index=True)
words = words.merge(manifest_ok[['uid', 'speaker', 'emotion', 'split']], on='uid')
assert len(words) == len(mfa)
print(words.shape)
words.head()


# %% 4.7  Relative pitch and loudness: each speaker's own train-split median is the zero point
ref = words[words.split == 'train'].groupby('speaker').agg(f0_ref=('f0_hz', 'median'), db_ref=('rms_db', 'median'))
words = words.drop(columns=[c for c in ['f0_ref', 'db_ref', 'f0_st', 'rms_rel_db'] if c in words]).join(ref, on='speaker')
words['f0_st'] = 12 * np.log2(words.f0_hz / words.f0_ref)           # semitones above / below the speaker's median
words['rms_rel_db'] = words.rms_db - words.db_ref
words.to_csv('data/full/prosody.csv', index=False)
ref.round(1)


# %% 4.8  Checks: are the features doing what emotion should do to them?
chk = words.groupby('emotion').agg(
    unvoiced_words=('f0_hz', lambda s: s.isna().mean()),
    median_st=('f0_st', 'median'), median_db=('rms_rel_db', 'median'),
    median_dur_ms=('dur_ms', 'median'), median_gap_ms=('gap_before_ms', 'median')).loc[EMOTIONS]
print(chk.round(2))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a, col, lab in zip(ax, ['f0_st', 'rms_rel_db', 'dur_ms'], ['semitones from speaker median', 'dB from speaker median', 'ms']):
    a.boxplot([words.loc[words.emotion == e, col].dropna() for e in EMOTIONS], showfliers=False)
    a.set_xticks(range(1, 6), labels=EMOTIONS)
    a.set(title=col, ylabel=lab)
fig.tight_layout()
plt.show()
