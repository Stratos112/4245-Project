# Why does pYIN leave some long words without a pitch? Frame-by-frame look at a few of them, then try the two likely levers on the same words.
# Run after section 4 (needs words, manifest_ok, by_uid, pitch_track and its constants). Runs pYIN on ~16 utterances several times: a minute or two.
import librosa

path_of = manifest_ok.set_index('uid').path
_cache = {}


def pyin_frames(uid, **overrides):
    """pYIN on one utterance with the notebook's settings plus any overrides: (f0, NaN where pYIN says unvoiced; voiced_prob; quiet-frame mask)."""
    key = (uid, tuple(sorted(overrides.items())))
    if key not in _cache:
        y, _ = sf.read(path_of[uid])
        f0, _, prob = librosa.pyin(y.astype(np.float32), fmin=F_MIN, fmax=F_MAX, sr=SR, frame_length=FRAME, hop_length=HOP, **overrides)
        db = pitch_track(y)[2]                               # frame loudness, as the extraction used it
        _cache[key] = (f0, prob, db < db.max() - SILENCE_DB)
    return _cache[key]


def frames_of(uid, word_idx):
    w = by_uid[uid].set_index('word_idx').loc[word_idx]
    i0 = int(round(w.start_ms / 10))
    return i0, max(int(round(w.end_ms / 10)), i0 + 1)


# long words (>= 20 frames) pYIN left empty, from the two lowest-pitched speakers' Angry / Surprise utterances, and long words from the same pool that got a pitch
long_words = words[words.n_frames >= 20]
pool = long_words[long_words.speaker.astype(str).str.zfill(4).isin(['0013', '0020']) & long_words.emotion.isin(['Angry', 'Surprise'])]
assert len(pool), 'no long words found for speakers 0013 / 0020: is `words` the pYIN table from 4.6 / 4.7?'
drop, ctrl = pool[pool.f0_hz.isna()], pool[pool.f0_hz.notna()]
print(f'{len(drop)} dropped long words in that pool ({len(drop) / len(pool):.1%} of its long words)')
assert len(drop) and len(ctrl), 'nothing to compare in this pool'
drop, ctrl = drop.sample(min(8, len(drop)), random_state=SEED), ctrl.sample(min(8, len(ctrl)), random_state=SEED)

# A. frame by frame: probability (digit = tenths, 9 = 0.9+), pYIN's voiced decision, and frames below the silence cutoff
print('\nA. per frame (10 ms each):  prob = voiced probability in tenths | voiced = pYIN decision (V) | quiet = under the silence cutoff (q)\n')
for r in drop.itertuples():
    f0, prob, quiet = pyin_frames(r.uid)
    i0, i1 = frames_of(r.uid, r.word_idx)
    p, v, q = prob[i0:i1], ~np.isnan(f0[i0:i1]), quiet[i0:i1]
    print(f'{r.uid} {r.emotion} "{r.word}" {i1 - i0} frames | mean prob {p.mean():.2f} | prob > 0.5 in {(p > .5).sum()} | pYIN voiced in {v.sum()} | quiet {q.sum()}')
    print('   prob  ', ''.join(str(min(9, int(x * 10))) for x in p))
    print('   voiced', ''.join('V' if x else '.' for x in v))
    print('   quiet ', ''.join('q' if x else ' ' for x in q))
print('\nhow to read it: digits mostly 5-9 but few V = the decoder is too sticky (raise switch_prob) | digits mostly 0-2 = the dip-depth prior is too strict (beta_parameters) | lots of q = the silence cutoff is removing them')

# B. the same words under different settings
settings = {'default (what ran)': {}, 'switch_prob 0.05': dict(switch_prob=.05), 'switch_prob 0.2': dict(switch_prob=.2),
            'beta (2, 8)': dict(beta_parameters=(2, 8)), 'switch 0.05 + beta (2, 8)': dict(switch_prob=.05, beta_parameters=(2, 8))}


def word_pitch(uid, word_idx, **kw):
    f0, prob, quiet = pyin_frames(uid, **kw)
    i0, i1 = frames_of(uid, word_idx)
    seg = np.where(quiet[i0:i1], np.nan, f0[i0:i1])
    seg = seg[~np.isnan(seg)]
    return len(seg), (np.median(seg) if len(seg) >= MIN_VOICED else np.nan)


base = None
rows = []
for name, kw in settings.items():
    d = [word_pitch(r.uid, r.word_idx, **kw) for r in drop.itertuples()]
    c = np.array([word_pitch(r.uid, r.word_idx, **kw)[1] for r in ctrl.itertuples()])
    base = c if base is None else base                       # the default setting's pitches for the control words
    both = ~np.isnan(c) & ~np.isnan(base)
    rows.append({'setting': name,
                 'dropped words: mean voiced frames': np.mean([n for n, _ in d]),
                 'dropped words that now get a pitch': f'{sum(~np.isnan(p) for _, p in d)} / {len(d)}',
                 'control words that lose their pitch': int((np.isnan(c) & ~np.isnan(base)).sum()),
                 'control words that move > 1 semitone': int((np.abs(12 * np.log2(c[both] / base[both])) > 1).sum())})
print('\nB. same words, different pYIN settings (control words = long words that already had a pitch; they should not change)')
display(pd.DataFrame(rows).round(1).set_index('setting'))
