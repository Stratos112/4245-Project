# Sandbox cells for section 4 of emotion_classification_gpu.ipynb (NOT for the graded notebook).
# One `# %%` block = one notebook cell; `# %% [markdown]` blocks are markdown. Replaces the old 4.2-4.8 and the pYIN diagnostic cell.
# Assumes 4.1 (mfa, manifest_ok, by_uid) and the earlier cells (np, pd, plt, librosa, sf, tqdm, Path, SR, SEED, EMOTIONS, SPEAKERS) have run.

# %% [markdown]
# ### Pitch-tracker experiment (sandbox)
# Which pitch tracker and which settings give the MIDI conversion the best per-word pitch? The plan:
# 1. **4.2-4.4**: a registry of configurations (numpy YIN, pYIN, several settings of each), a cache of their *frame-level* tracks (so voicing / silence / `MIN_VOICED` rules can be changed later without recomputing anything), and a function that turns a track into the per-word table.
# 2. **4.5-4.9**: *screen* every configuration on a stratified sample (30 utterances per speaker x emotion = 1,500 utterances), compare them on the metrics, sweep the free post-hoc knobs, and pick a winner.
# 3. **4.10-4.12**: run only the winner (plus the cheap YIN configurations) on all utterances, reusing the screened frames, and carry its `words` table on into section 5.

# %% 4.2  The configurations to compare, and how one frame track is computed
import hashlib, json, os, sys, time, multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait
from IPython.display import HTML, display

PSR, PHOP = 16000, 160               # sample rate and hop for everything in this section: 10 ms = MFA's time grid; frame i is centred on i * 10 ms.
                                     # Deliberately not named SR / PHOP: other cells (545 aligner) use similar names, and a kernel that has run them
                                     # silently computed a whole run on a 5 ms grid (the cache then looked valid but was on the wrong time grid).
FRAME_MS = 1000 * PHOP / PSR
assert SR == PSR, f'the notebook SR is {SR}, this section expects {PSR}'
MIN_VOICED = 3                       # a word needs >= 3 voiced frames (30 ms) to get a pitch (swept in 4.8)
SILENCE_DB = 40                      # frames this far below the utterance's loudest frame count as silence (swept in 4.8)
LONG_FRAMES = 20                     # a "long word" is >= 200 ms: the words pYIN dropped whole
REF_PYIN, REF_YIN = 'pyin_base', 'yin_800'     # the reference configurations the comparison metrics are measured against

# method 'yin': the numpy YIN written for this notebook (frame = analysis frame in samples, thresh = YIN's absolute threshold,
#               voiced_ap = a frame is voiced if its best dip is below this). It has no voicing model, so voicing is a threshold.
# method 'pyin': librosa.pyin (kw = extra keyword arguments). Its frame tracks keep the raw pitch estimate even where it says unvoiced.
CONFIGS = {
    'rms':              dict(method='rms'),                                   # frame loudness, shared by every configuration
    'yin_600':          dict(method='yin', frame=1024, fmin=60, fmax=600, thresh=.15, voiced_ap=.25),   # the first full pass
    'yin_800':          dict(method='yin', frame=1024, fmin=65, fmax=800, thresh=.15, voiced_ap=.25),   # same, with pYIN's pitch range
    'yin_800_f640':     dict(method='yin', frame=640,  fmin=65, fmax=800, thresh=.15, voiced_ap=.25),   # shorter frame (40 ms)
    'yin_800_t25':      dict(method='yin', frame=1024, fmin=65, fmax=800, thresh=.25, voiced_ap=.35),   # more lenient dip threshold
    'pyin_base':        dict(method='pyin', frame=1024, fmin=65, fmax=800),                             # what ran on 2026-12-09
    'pyin_f640':        dict(method='pyin', frame=640,  fmin=65, fmax=800),
    'pyin_f512':        dict(method='pyin', frame=512,  fmin=65, fmax=800),
    'pyin_beta28':      dict(method='pyin', frame=1024, fmin=65, fmax=800, kw=dict(beta_parameters=(2, 8))),    # prior favours higher thresholds
    'pyin_f640_beta28': dict(method='pyin', frame=640,  fmin=65, fmax=800, kw=dict(beta_parameters=(2, 8))),
    'pyin_f512_beta28': dict(method='pyin', frame=512,  fmin=65, fmax=800, kw=dict(beta_parameters=(2, 8))),
}


def fit(a, n, fill):
    """Trim or pad a frame array to exactly n frames."""
    a = np.asarray(a)[:n]
    return a if len(a) == n else np.concatenate([a, np.full(n - len(a), fill, a.dtype)])


def rms_db_track(y):
    """Frame loudness (dB) on a 25 ms window around each 10 ms frame centre."""
    x = np.lib.stride_tricks.sliding_window_view(np.pad(y.astype(np.float64), 200, mode='reflect'), 400)[::PHOP]
    return 20 * np.log10(np.maximum(np.sqrt(np.mean(x ** 2, axis=1)), 1e-8))


def yin_raw(y, c):
    """numpy YIN. Returns the pitch estimate of every frame (never NaN) and its aperiodicity (small = periodic)."""
    frame = c['frame']
    y = np.pad(y.astype(np.float64), frame // 2, mode='reflect')
    x = np.lib.stride_tricks.sliding_window_view(y, frame)[::PHOP]                  # (n_frames, frame)
    t_min, t_max = int(PSR / c['fmax']), int(PSR / c['fmin'])
    win = frame - t_max                                                             # integration window

    # difference function d(tau) = sum_j (x_j - x_{j+tau})^2 = E(0..win) + E(tau..tau+win) - 2 * cross-correlation
    n_fft = 2 * frame
    cross = np.fft.irfft(np.conj(np.fft.rfft(x[:, :win], n_fft)) * np.fft.rfft(x, n_fft), n_fft)[:, :t_max + 1]
    energy = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x ** 2, axis=1)], axis=1)
    tau = np.arange(t_max + 1)
    d = energy[:, [win]] + (energy[:, win + tau] - energy[:, tau]) - 2 * cross

    # cumulative mean normalized difference
    d[:, 0] = 0
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * tau[1:] / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)

    # first dip under the threshold (then slide down to its minimum); if there is none, the deepest dip
    seg = cmnd[:, t_min:t_max]
    below = seg < c['thresh']
    pick = np.where(below.any(1), below.argmax(1), seg.argmin(1)) + t_min
    rows = np.arange(len(x))
    for _ in range(t_max):
        step = ((pick + 1 < t_max) & (cmnd[rows, np.minimum(pick + 1, t_max)] < cmnd[rows, pick]) & (cmnd[rows, pick] < c['thresh']))
        if not step.any():
            break
        pick = pick + step

    # parabolic interpolation around the dip for a sub-sample period
    a, b, cc = cmnd[rows, pick - 1], cmnd[rows, pick], cmnd[rows, np.minimum(pick + 1, t_max)]
    denom = a - 2 * b + cc
    shift = np.where(np.abs(denom) > 1e-12, 0.5 * (a - cc) / denom, 0)
    return PSR / (pick + np.clip(shift, -1, 1)), cmnd[rows, pick]


def compute_one(y, c):
    """One utterance, one configuration -> dict of per-frame arrays (all the same length, 1 + len(y) // PHOP)."""
    n = len(y) // PHOP + 1
    if c['method'] == 'rms':
        return dict(db=fit(rms_db_track(y), n, -160.0).astype(np.float32))
    if c['method'] == 'yin':
        f0, ap = yin_raw(y, c)
        conf, voiced = 1 - ap, ap < c['voiced_ap']                                   # conf: periodicity, bigger = more voiced
    else:
        f0, voiced, conf = librosa.pyin(y.astype(np.float32), fmin=c['fmin'], fmax=c['fmax'], sr=PSR, frame_length=c['frame'],
                                        hop_length=PHOP, fill_na=None, **c.get('kw', {}))   # conf: voiced probability
    return dict(f0=fit(f0, n, np.nan).astype(np.float32), conf=np.nan_to_num(fit(conf, n, 0.0)).astype(np.float32),
                voiced=fit(voiced, n, False).astype(bool))


# %% 4.3  Frame-track cache (one file per configuration and speaker, filled incrementally) and the parallel runner
CACHE_DIR = Path('data/full/frames')                 # delete a configuration's folder to redo it; editing its CONFIGS entry invalidates it too
SERIAL = False                                       # True: no worker processes, one job at a time in this process (tells a worker problem from a slow tracker)
path_of = manifest_ok.set_index('uid').path


def cfg_id(name):
    return hashlib.md5(json.dumps(CONFIGS[name], sort_keys=True, default=str).encode()).hexdigest()[:10]


def cache_path(name, spk):
    return CACHE_DIR / name / f'{spk}.npz'


_expected = {}


def expected_frames(u):
    """Frames a track of this utterance must have on the 10 ms grid (from the wav header, memoized)."""
    if u not in _expected:
        _expected[u] = sf.info(path_of[u]).frames // PHOP + 1
    return _expected[u]


def stored_uids(name, spk):
    """-> (all uids stored in the file, the subset whose stored length matches the audio). Stale ones were computed on another grid."""
    p = cache_path(name, spk)
    if not p.exists():
        return [], set()
    z = np.load(p)
    if str(z['cfg_id']) != cfg_id(name):
        return [], set()
    uids = z['uids'].tolist()
    return uids, {u for u, n in zip(uids, z['lens'].tolist()) if n == expected_frames(u)}


def cached_uids(name, spk):
    return stored_uids(name, spk)[1]


def load_cache(name, spk):
    """-> ({uid: {array name: frames}} for the valid utterances only, seconds spent computing the file so far)"""
    p = cache_path(name, spk)
    if not p.exists():
        return {}, 0.0
    z = np.load(p)
    if str(z['cfg_id']) != cfg_id(name):
        return {}, 0.0
    keys = [k for k in z.files if k not in ('uids', 'lens', 'cfg_id', 'secs')]
    arrays = {k: z[k] for k in keys}                                  # decompress each array once
    off = np.concatenate([[0], np.cumsum(z['lens'])])
    return ({u: {k: arrays[k][off[i]:off[i + 1]] for k in keys} for i, u in enumerate(z['uids'].tolist())
             if off[i + 1] - off[i] == expected_frames(u)}, float(z['secs']))


def save_cache(name, spk, data, secs):
    uids = sorted(data)
    keys = list(data[uids[0]])
    p = cache_path(name, spk)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, uids=np.array(uids), lens=np.array([len(data[u][keys[0]]) for u in uids]),
                            cfg_id=cfg_id(name), secs=secs, **{k: np.concatenate([data[u][k] for u in uids]) for k in keys})
    tmp.replace(p)                                                    # a finished file is never half-written


_JOBS, _done = [], None


def run_task(j):
    name, spk, todo = _JOBS[j]
    have, secs = load_cache(name, spk)
    t0 = time.time()
    for u in todo:
        y, _ = sf.read(path_of[u])
        have[u] = compute_one(y, CONFIGS[name])
        assert len(next(iter(have[u].values()))) == expected_frames(u), f'{name} {u}: {len(next(iter(have[u].values())))} frames, expected {expected_frames(u)}'
        _done[j] += 1
    save_cache(name, spk, have, secs + time.time() - t0)
    return j


def status_text(futs, t0):
    now = time.time() - t0
    per = {}
    for j, (name, spk, todo) in enumerate(_JOBS):
        d = per.setdefault(name, [0, 0, 0, 0])                        # done, total, running jobs, failed jobs
        d[0] += _done[j]; d[1] += len(todo)
        d[2] += int(futs[j].running()); d[3] += int(futs[j].done() and futs[j].exception() is not None)
    done, total = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
    eta = f'{(total - done) / (done / max(now, 1e-9)) / 60:.0f} min' if done else '?'
    lines = [f'elapsed {now:5.0f} s | {done}/{total} utterances | ETA {eta} | load average {os.getloadavg()[0]:.1f}']
    lines += [f'{name:20}{d[0]:>7}/{d[1]:<7} {"running " + str(d[2]) + " job(s)" if d[2] else ""} {"FAILED " + str(d[3]) + " job(s)" if d[3] else ""}'
              for name, d in per.items()]
    return '\n'.join(lines)


def run_jobs(requests):
    """requests: [(configuration name, [uids])]. Computes only what is not cached yet, one job per (configuration, speaker). Returns {job: error}."""
    global _JOBS, _done
    jobs, stale = [], {}
    for name, uids in requests:
        by_spk = {}
        for u in uids:
            by_spk.setdefault(u[:4], []).append(u)
        for spk, us in by_spk.items():
            stored, have = stored_uids(name, spk)
            if len(stored) > len(have):
                stale[name] = stale.get(name, 0) + len(stored) - len(have)
            todo = [u for u in us if u not in have]
            if todo:
                jobs.append((name, spk, todo))
    for name, k in stale.items():
        print(f'{name}: {k} cached utterances have a frame count that does not match their audio (computed on another time grid): they are recomputed')
    if not jobs:
        print('everything asked for is already cached')
        return {}
    jobs.sort(key=lambda j: (CONFIGS[j[0]]['method'] != 'pyin', -len(j[2])))      # slow pYIN jobs first
    _JOBS, _done = jobs, multiprocessing.Array('i', len(jobs), lock=False)
    n_cpu = len(os.sched_getaffinity(0))
    n_workers = max(1, min(len(jobs), n_cpu))
    n_pyin = sum(len(j[2]) for j in jobs if CONFIGS[j[0]]['method'] == 'pyin')
    n_other = sum(len(j[2]) for j in jobs) - n_pyin
    print(f'{len(jobs)} jobs: {n_pyin} pYIN + {n_other} other utterances | {n_cpu} usable cpus | '
          f'estimated {(n_pyin * 0.5 + n_other * 0.05) / (1 if SERIAL else n_workers) / 60:.0f} min (pYIN ~0.5 s per utterance per core)')
    errors, t0 = {}, time.time()
    if SERIAL:
        for j in range(len(jobs)):
            try:
                run_task(j)
            except Exception as e:
                errors[jobs[j][:2]] = repr(e)
            print(f'job {j + 1}/{len(jobs)} {jobs[j][:2]} {time.time() - t0:.0f} s')
    else:
        handle = display(HTML(''), display_id=True)
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context('fork')) as pool:
            futs = [pool.submit(run_task, j) for j in range(len(jobs))]
            while True:
                _, pending = wait(futs, timeout=5)
                if handle is not None:
                    handle.update(HTML('<pre>' + status_text(futs, t0) + '</pre>'))
                if not pending:
                    break
        print(status_text(futs, t0))                                  # plain text too, in case the HTML display is lost
        errors = {jobs[j][:2]: repr(f.exception()) for j, f in enumerate(futs) if f.exception() is not None}
    print(f'done in {(time.time() - t0) / 60:.1f} min' + (f' | {len(errors)} job(s) FAILED:' if errors else ''))
    for k, v in errors.items():
        print('  ', k, v)
    _memo.clear()
    return errors


# %% 4.4  From frame tracks to a per-word table (no tracker runs here: this only reads the cache, so it is cheap to repeat)
_memo = {}

# the part of the word table that does not depend on the tracker: times, durations, gaps, frame indices
WORDS0 = mfa[['uid', 'word_idx', 'word', 'start_ms', 'end_ms']].sort_values(['uid', 'word_idx']).reset_index(drop=True)
_first = WORDS0.groupby('uid').start_ms.transform('first')
WORDS0['onset_ms'] = WORDS0.start_ms - _first                                      # time since the first word started
WORDS0['dur_ms'] = WORDS0.end_ms - WORDS0.start_ms
WORDS0['gap_before_ms'] = WORDS0.start_ms - WORDS0.groupby('uid').end_ms.shift(1).fillna(_first)   # silence since the previous word ended
WORDS0['i0'] = np.rint(WORDS0.start_ms / FRAME_MS).astype(int)
WORDS0['i1'] = np.maximum(np.rint(WORDS0.end_ms / FRAME_MS).astype(int), WORDS0.i0 + 1)  # a word always covers at least one frame
WORDS0 = WORDS0.merge(manifest_ok[['uid', 'speaker', 'emotion', 'split']], on='uid')


def have_all(name, uids):
    by_spk = {}
    for u in uids:
        by_spk.setdefault(u[:4], []).append(u)
    return all(set(us) <= cached_uids(name, spk) for spk, us in by_spk.items())


def tracks(name, uids):
    """Cached frame arrays of the (sorted) uids, concatenated, plus `off`: where each utterance starts.
    Every configuration is trimmed / padded to the loudness track's frame count; utterances where they differed are reported."""
    key = (name, len(uids), uids[0], uids[-1])
    if key not in _memo:
        got = {}
        for spk in sorted({u[:4] for u in uids}):
            got.update(load_cache(name, spk)[0])
        keys = list(got[uids[0]])
        own = np.array([len(got[u][keys[0]]) for u in uids])
        want = own if name == 'rms' else np.diff(tracks('rms', uids)['off'])
        bad = np.flatnonzero(own != want)
        if len(bad):
            print(f'WARNING {name}: {len(bad)} of {len(uids)} utterances have a different frame count than the loudness track, '
                  f'aligned to it (uid, {name} frames, loudness frames): {[(uids[i], int(own[i]), int(want[i])) for i in bad[:5]]}')
        arrays = {k: np.concatenate([fit(got[u][k], int(want[i]), np.nan if got[u][k].dtype.kind == 'f' else False)
                                     for i, u in enumerate(uids)]) for k in keys}
        _memo[key] = dict(off=np.concatenate([[0], np.cumsum(want)]), **arrays)
    return _memo[key]


def voiced_mask(T, R, rule=None, silence_db=None):
    """Voiced AND not silent. rule=None: the tracker's own voicing; rule=x: conf > x (YIN: periodicity, pYIN: voiced probability)."""
    silence_db = SILENCE_DB if silence_db is None else silence_db
    off = T['off']
    loud = R['db'] > np.repeat(np.maximum.reduceat(R['db'], off[:-1]), np.diff(off)) - silence_db
    return (T['voiced'] if rule is None else T['conf'] > rule) & loud & np.isfinite(T['f0'])


def word_table(name, uids, min_voiced=None, silence_db=None, rule=None):
    """One row per word: the old 4.3 table (pitch = median of the voiced frames, rms_db = mean power), from cached tracks."""
    min_voiced = MIN_VOICED if min_voiced is None else min_voiced
    T, R = tracks(name, uids), tracks('rms', uids)
    f0m = np.where(voiced_mask(T, R, rule, silence_db), T['f0'], np.nan)
    sub = WORDS0[WORDS0.uid.isin(set(uids))]
    uix = np.searchsorted(np.array(uids), sub.uid.values)
    off = T['off']
    end = off[uix + 1]
    a = np.minimum(off[uix] + sub.i0.values, end)
    b = np.minimum(off[uix] + sub.i1.values, end)
    cum_voiced = np.concatenate([[0], np.cumsum(~np.isnan(f0m))])
    n_voiced = cum_voiced[b] - cum_voiced[a]
    f0_hz = np.full(len(sub), np.nan)
    for i in np.flatnonzero(n_voiced >= min_voiced):
        seg = f0m[a[i]:b[i]]
        f0_hz[i] = np.median(seg[~np.isnan(seg)])
    power = np.concatenate([[0], np.cumsum(10 ** (R['db'].astype(np.float64) / 10))])
    n_frames = b - a
    rms_db = np.where(n_frames > 0, 10 * np.log10(np.maximum((power[b] - power[a]) / np.maximum(n_frames, 1), 1e-30)), np.nan)
    return sub[['uid', 'word_idx', 'word', 'onset_ms', 'dur_ms', 'gap_before_ms']].assign(
        n_frames=n_frames, n_voiced=n_voiced, f0_hz=f0_hz, rms_db=rms_db,
        speaker=sub.speaker.values, emotion=sub.emotion.values, split=sub.split.values).reset_index(drop=True)


def relative(T):
    """Speaker-relative pitch and loudness: each speaker's own train-split median is the zero point."""
    ref = T[T.split == 'train'].groupby('speaker').agg(f0_ref=('f0_hz', 'median'), db_ref=('rms_db', 'median'))
    T = T.drop(columns=[c for c in ['f0_ref', 'db_ref', 'f0_st', 'rms_rel_db'] if c in T]).join(ref, on='speaker')
    T['f0_st'] = 12 * np.log2(T.f0_hz / T.f0_ref)
    T['rms_rel_db'] = T.rms_db - T.db_ref
    return T, ref


def hybrid(primary, fallback):
    """Primary's pitch where it has one, else the fallback tracker's (same rows in both)."""
    assert (primary.uid.values == fallback.uid.values).all() and (primary.word_idx.values == fallback.word_idx.values).all()
    out = primary.copy()
    fill = out.f0_hz.isna() & fallback.f0_hz.notna()
    out.loc[fill, 'f0_hz'] = fallback.f0_hz[fill]
    return out


def frame_stats(name, uids, silence_db=None):
    """Frame-level quality without ground truth: how much of the loud signal is voiced, and how often the pitch jumps implausibly."""
    T, R = tracks(name, uids), tracks('rms', uids)
    off, lens = T['off'], np.diff(T['off'])
    V = voiced_mask(T, R, None, silence_db)
    silence_db = SILENCE_DB if silence_db is None else silence_db
    loud = R['db'] > np.repeat(np.maximum.reduceat(R['db'], off[:-1]), lens) - silence_db
    utt = np.repeat(np.arange(len(lens)), lens)
    pair = V[:-1] & V[1:] & (utt[:-1] == utt[1:])
    jump = 12 * np.abs(np.log2(T['f0'][1:] / T['f0'][:-1]))[pair]
    return dict(voiced_frames=100 * V.sum() / loud.sum(), jumps_1k=1000 * (jump > 3).mean())     # > 3 semitones in 10 ms is not speech


def secs_per_utt(name):
    tot, n = 0.0, 0
    for spk in SPEAKERS:
        d, s = load_cache(name, spk)
        tot, n = tot + s, n + len(d)
    return tot / n if n else np.nan


def parts(name):
    """'hyb:pyin_f640+yin_800' -> ['pyin_f640', 'yin_800']; a plain name -> [name]."""
    return name[4:].split('+') if name.startswith('hyb:') else [name]


# %% 4.5  The screening set, and every configuration on it (the expensive step: pYIN, once per configuration)
SCREEN_PER_CELL = 30                                  # utterances per speaker x emotion -> 1,500 utterances
SCREEN_CONFIGS = [n for n in CONFIGS if n != 'rms']
SCREEN_UIDS = sorted(manifest_ok.groupby(['speaker', 'emotion']).sample(n=SCREEN_PER_CELL, random_state=SEED).uid)
print(f'{len(SCREEN_UIDS)} screening utterances, {int(WORDS0.uid.isin(set(SCREEN_UIDS)).sum())} words, {len(SCREEN_CONFIGS)} configurations')

errors = run_jobs([(n, SCREEN_UIDS) for n in ['rms'] + SCREEN_CONFIGS])

# %% 4.6  Screening results: one row per configuration
def eta2(values, groups):
    v, g = pd.Series(values.values), pd.Series(groups.values)
    ok = v.notna()
    v, g = v[ok], g[ok]
    return sum(len(x) * (x.mean() - v.mean()) ** 2 for _, x in v.groupby(g)) / ((v - v.mean()) ** 2).sum()


def emotion_signal(T):
    """How much emotion does the pitch alone carry? eta^2 of utterance mean pitch / pitch range, and 5-fold CV accuracy of a logistic regression on 4 pitch numbers."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    T = T.assign(pitched=T.f0_st.notna().astype(float))
    u = T.groupby('uid').agg(mean_st=('f0_st', 'mean'), sd_st=('f0_st', 'std'), lo=('f0_st', 'min'), hi=('f0_st', 'max'),
                             pitched=('pitched', 'mean'), emotion=('emotion', 'first'))
    u['range_st'] = u.hi - u.lo
    X = u[['mean_st', 'sd_st', 'range_st', 'pitched']].fillna(0)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    acc = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X, u.emotion, cv=cv).mean()
    return eta2(u.mean_st, u.emotion), eta2(u.range_st, u.emotion), acc


def evaluate(name, T, FS, secs, tables):
    """T: relative word table of this configuration; tables: all tables of the same words (for the reference comparisons)."""
    nan = float('nan')
    Tb, Ty = tables.get(REF_PYIN), tables.get(REF_YIN)
    n = T.n_frames
    long = n >= LONG_FRAMES
    r = {'config': name,
         'no_pitch': 100 * T.f0_hz.isna().mean(),
         'np_short': 100 * T.f0_hz[n <= 5].isna().mean(),
         'np_mid': 100 * T.f0_hz[(n > 5) & ~long].isna().mean(),
         'np_long': 100 * T.f0_hz[long].isna().mean(),
         'utt_gaps': 100 * T.assign(m=T.f0_hz.isna()).groupby('uid').m.any().mean(),
         'above12': 100 * (T.f0_st > 12).mean(), 'below12': 100 * (T.f0_st < -12).mean(),
         'voiced_frames': FS['voiced_frames'] if FS else nan, 'jumps_1k': FS['jumps_1k'] if FS else nan,
         'hard_recov': nan, 'hard_vs_yin': nan, 'ctrl_lost': nan, 'ctrl_moved': nan}
    if Tb is not None:
        hard = (Tb.n_frames >= LONG_FRAMES) & (Tb.n_voiced == 0)                  # long words the baseline pYIN gave no frame at all
        ctrl = (Tb.n_frames >= LONG_FRAMES) & Tb.f0_hz.notna()
        r['hard_recov'] = 100 * T.f0_hz[hard].notna().mean()
        r['ctrl_lost'] = 100 * T.f0_hz[ctrl].isna().mean()
        both = ctrl & T.f0_hz.notna()
        r['ctrl_moved'] = 100 * (np.abs(12 * np.log2(T.f0_hz[both] / Tb.f0_hz[both])) > 1).mean()
        if Ty is not None:
            m = hard & T.f0_hz.notna() & Ty.f0_hz.notna()
            r['hard_vs_yin'] = 100 * (np.abs(12 * np.log2(T.f0_hz[m] / Ty.f0_hz[m])) < 1.5).mean() if m.sum() >= 5 else nan
    r['eta2_mean'], r['eta2_range'], r['emo_acc'] = emotion_signal(T)
    r['emo_acc'] *= 100
    r['sec_utt'] = secs
    return r


LEGEND = """columns (percent unless noted):
  no_pitch / np_short (<=5 frames) / np_mid / np_long (>=20 frames): words that got no pitch; utt_gaps: utterances with at least one such word
  above12 / below12: words more than 12 semitones above / below the speaker's median (octave errors, or real peaks)
  voiced_frames: voiced share of the loud frames; jumps_1k: pitch jumps > 3 semitones in 10 ms, per 1000 voiced frame pairs (implausible = tracking errors)
  hard_recov: of the long words pyin_base gave no pitch at all, how many this configuration gives one; hard_vs_yin: of those, how many land within 1.5 semitones of yin_800
  ctrl_lost / ctrl_moved: of the long words pyin_base did pitch, how many lose their pitch / move > 1 semitone here (stability of what already worked)
  eta2_mean / eta2_range (0-1): how much of the variance in utterance mean pitch / pitch range is explained by emotion; emo_acc: 5-fold CV accuracy of a logistic regression on 4 pitch numbers (chance 20)
  sec_utt: tracker seconds per utterance, measured with all workers busy (a rough ranking, not a benchmark)"""


def compare(uids, names, hybrids=True):
    """Word tables, frame stats and the metrics table for the configurations in `names` that are fully cached for `uids`."""
    avail = [n for n in names if have_all(n, uids) and have_all('rms', uids)]
    raw = {n: word_table(n, uids) for n in avail}
    FS = {n: frame_stats(n, uids) for n in avail}
    if hybrids:
        for p in [n for n in avail if n.startswith('pyin')]:
            if REF_YIN in avail:
                raw[f'hyb:{p}+{REF_YIN}'] = hybrid(raw[p], raw[REF_YIN])
    tables = {n: relative(T)[0] for n, T in raw.items()}
    res = pd.DataFrame([evaluate(n, tables[n], FS.get(n), secs_per_utt(n) if n in FS else float('nan'), tables) for n in tables]).set_index('config')
    return res, tables, raw, avail


res, tables, raw, avail = compare(SCREEN_UIDS, SCREEN_CONFIGS)
print(f'{len(avail)} of {len(SCREEN_CONFIGS)} configurations available for the comparison; missing: {sorted(set(SCREEN_CONFIGS) - set(avail))}')
print(res.sort_values('no_pitch').round(1).to_string())
print('\n' + LEGEND)
res.to_csv('data/full/prosody_experiment_screen.csv')

fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
order = res.sort_values('no_pitch').index
x = np.arange(len(order))
for k, (col, lab) in enumerate([('np_short', 'short (<=5 frames)'), ('np_mid', 'mid'), ('np_long', 'long (>=20 frames)')]):
    ax[0].bar(x + (k - 1) * .27, res.loc[order, col], width=.27, label=lab)
ax[0].set_xticks(x, labels=order, rotation=60, ha='right', fontsize=8)
ax[0].set(ylabel='% of words with no pitch', title='no pitch, by word length'); ax[0].legend()
ok = res.jumps_1k.notna()
ax[1].scatter(res.np_long[ok], res.jumps_1k[ok])
for n in res.index[ok]:
    ax[1].annotate(n, (res.np_long[n], res.jumps_1k[n]), fontsize=7, xytext=(3, 3), textcoords='offset points')
ax[1].set(xlabel='% of long words with no pitch (lower = better)', ylabel='pitch jumps per 1000 voiced frame pairs (lower = better)', title='coverage vs. tracking errors')
fig.tight_layout()
plt.show()

# %% 4.7  What do the dropped words look like in each tracker? (the old diagnostic, from the cache: no pYIN re-run)
base = raw.get(REF_PYIN)
pyin_names = [n for n in res.index if n.startswith('pyin_')]
best_pyin = res.loc[pyin_names, 'np_long'].idxmin() if pyin_names else None
show = [n for n in [REF_YIN, REF_PYIN, best_pyin] if n]
show = list(dict.fromkeys(show))
if base is not None:
    hard = base[(base.n_frames >= LONG_FRAMES) & (base.n_voiced == 0)]
    pick = hard.sample(min(5, len(hard)), random_state=SEED)
    TR = {n: tracks(n, SCREEN_UIDS) for n in show}
    VM = {n: voiced_mask(TR[n], tracks('rms', SCREEN_UIDS)) for n in show}
    fig, axes = plt.subplots(len(pick), len(show), figsize=(4.6 * len(show), 2.4 * len(pick)), squeeze=False)
    for row, w in enumerate(pick.itertuples()):
        w0 = WORDS0[(WORDS0.uid == w.uid) & (WORDS0.word_idx == w.word_idx)].iloc[0]
        ui = SCREEN_UIDS.index(w.uid)
        for col, n in enumerate(show):
            ax = axes[row, col]
            lo, hi = TR[n]['off'][ui], TR[n]['off'][ui + 1]
            s0, s1 = max(0, w0.i0 - 25), min(hi - lo, w0.i1 + 25)
            fr = np.arange(s0, s1)
            f0, conf = TR[n]['f0'][lo + s0:lo + s1], TR[n]['conf'][lo + s0:lo + s1]
            loud = VM[n][lo + s0:lo + s1]                                    # voiced and not silent: what the word table counts
            ax.axvspan(w0.i0, w0.i1, color='gray', alpha=.15)
            ax.semilogy(fr, f0, '.', ms=3, color='lightgray')
            ax.semilogy(fr[loud], f0[loud], '.', ms=4, color='C0')
            ax.set(ylim=(50, 900), title=f'{n}: {w.uid} {w.emotion} "{w.word}"', ylabel='Hz' if col == 0 else '')
            ax2 = ax.twinx()
            ax2.plot(fr, conf, color='C3', lw=.8, alpha=.7)
            ax2.set(ylim=(0, 1.02), ylabel='confidence' if col == len(show) - 1 else '')
    fig.suptitle('long words pyin_base gave no pitch (gray band = the word; blue = counted as voiced; gray dots = rejected raw estimates; red = confidence)', y=1.0, fontsize=9)
    fig.tight_layout()
    plt.show()

# %% 4.8  Free knobs: nothing is recomputed here, only the voicing / silence / MIN_VOICED rules applied to the cached frames
sweep = []
for n in dict.fromkeys([REF_PYIN, best_pyin, REF_YIN]):
    if n not in avail:
        continue
    grid = ([('own voicing', dict())] + [(f'conf > {x}', dict(rule=x)) for x in ((.65, .75, .85) if n.startswith('yin') else (.05, .2, .5))]
            + [(f'MIN_VOICED {m}', dict(min_voiced=m)) for m in (1, 2, 5)] + [(f'SILENCE_DB {s}', dict(silence_db=s)) for s in (30, 50, 60)])
    for lab, kw in grid:
        T = relative(word_table(n, SCREEN_UIDS, **kw))[0]
        long = T.n_frames >= LONG_FRAMES
        sweep.append({'config': n, 'setting': lab, 'no_pitch': 100 * T.f0_hz.isna().mean(), 'np_short': 100 * T.f0_hz[T.n_frames <= 5].isna().mean(),
                      'np_long': 100 * T.f0_hz[long].isna().mean(), 'above12': 100 * (T.f0_st > 12).mean(), 'below12': 100 * (T.f0_st < -12).mean(),
                      'jumps_1k': frame_stats(n, SCREEN_UIDS, kw.get('silence_db'))['jumps_1k'] if 'rule' not in kw else float('nan')})
sweep = pd.DataFrame(sweep)
print(sweep.round(1).to_string(index=False))
print('\n(conf > x replaces the tracker\'s own voicing: YIN conf = 1 - aperiodicity, pYIN conf = voiced probability; jumps_1k only for the tracker\'s own voicing)')
sweep.to_csv('data/full/prosody_experiment_sweep.csv', index=False)

# %% 4.9  Pick the winner (WINNER = 'auto', or name a configuration / 'hyb:<pyin>+<yin>' to override)
WINNER = 'auto'
# rule for 'auto': among the configurations whose tracking errors are no worse than pyin_base's (jumps_1k <= 1.25x, above12 <= 1.1x),
# take the one that leaves the fewest words without a pitch. Hybrids (pYIN's pitch, YIN's where pYIN has none) have no frame stats, so their
# jump rate is taken from their pYIN part. emotion signal and speed are reported but not part of the rule: look at them before trusting 'auto'.
cand = res.copy()
cand['jumps_ref'] = [res.jumps_1k[parts(n)[0]] for n in cand.index]
if REF_PYIN in cand.index:
    guard = (cand.jumps_ref <= 1.25 * cand.jumps_ref[REF_PYIN]) & (cand.above12 <= 1.1 * cand.above12[REF_PYIN])
else:
    guard = pd.Series(True, index=cand.index)
ranked = cand[guard].sort_values(['no_pitch', 'sec_utt'])
print('passing the guard, best first:')
print(ranked[['no_pitch', 'np_long', 'above12', 'jumps_ref', 'emo_acc', 'sec_utt']].round(2).head(6).to_string())
if WINNER == 'auto':
    WINNER = ranked.index[0]
print('\nWINNER =', WINNER)
assert all(p in CONFIGS for p in parts(WINNER)), 'unknown configuration'

# %% 4.10  The full corpus: only what the write-up needs (the winner, plus the cheap YIN configurations). The screened frames are reused.
FULL_YIN = True                      # also run the numpy YIN configurations on everything (cheap), for a full-corpus YIN vs. pYIN table
FULL_EXTRA = []                      # e.g. ['pyin_base'] to also run the baseline on all 17,500 utterances (~15 min on 10 cores)
ALL_UIDS = sorted(manifest_ok.uid)
full_names = list(dict.fromkeys(parts(WINNER) + FULL_EXTRA + ([n for n in CONFIGS if n.startswith('yin_')] if FULL_YIN else [])))
errors = run_jobs([(n, ALL_UIDS) for n in ['rms'] + full_names])
assert not errors, 'a job failed, see above'

res_full, tables_full, raw_full, avail_full = compare(ALL_UIDS, full_names, hybrids=False)
if len(parts(WINNER)) == 2:
    raw_full[WINNER] = hybrid(raw_full[parts(WINNER)[0]], raw_full[parts(WINNER)[1]])
    tables_full[WINNER] = relative(raw_full[WINNER])[0]
    res_full.loc[WINNER] = pd.Series(evaluate(WINNER, tables_full[WINNER], None, float('nan'), tables_full)).drop('config')
print(res_full.sort_values('no_pitch').round(1).to_string())
print('\n(columns as in 4.6; the reference comparisons need pyin_base on all utterances, so they are empty unless FULL_EXTRA includes it)')
res_full.to_csv('data/full/prosody_experiment_full.csv')

# the winner's table is the one the rest of the notebook uses
PITCH = WINNER.replace(':', '_').replace('+', '_')
words, ref = relative(raw_full[WINNER])
words.to_csv(f'data/full/prosody_{PITCH}.csv', index=False)
print(f'\nwords: {words.shape} for {WINNER}, saved to data/full/prosody_{PITCH}.csv')
ref.round(1)

# %% 4.11  Checks: are the features doing what emotion should do to them?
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

# %% 4.12  Look at five emotions saying the same sentence (speaker 0011), winner's pitch track
spk = '0011'
sentence = manifest_ok[(manifest_ok.speaker == spk) & (manifest_ok.uid == '0011_000001')].text.iloc[0]
same = manifest_ok[(manifest_ok.speaker == spk) & (manifest_ok.text == sentence)].set_index('emotion').loc[EMOTIONS]
plot_uids = sorted(same.uid)
main = parts(WINNER)[0]
TRp, RRp = tracks(main, plot_uids), tracks('rms', plot_uids)
Vp = voiced_mask(TRp, RRp)

fig, axes = plt.subplots(len(EMOTIONS), 1, figsize=(11, 11), sharex=True)
for ax, (emo, r) in zip(axes, same.iterrows()):
    ui = plot_uids.index(r.uid)
    lo, hi = TRp['off'][ui], TRp['off'][ui + 1]
    t = np.arange(hi - lo) * 0.01
    ax.plot(t, np.where(Vp[lo:hi], TRp['f0'][lo:hi], np.nan), '.', ms=3, color='C0')
    ax.set(ylim=(50, 850), ylabel=f'{emo}\nF0 (Hz)')
    ax2 = ax.twinx()
    ax2.plot(t, RRp['db'][lo:hi], color='C1', lw=1, alpha=.7)
    ax2.set(ylim=(-80, 0), ylabel='RMS (dB)')
    for w in mfa[mfa.uid == r.uid].itertuples():
        ax.axvspan(w.start_ms / 1000, w.end_ms / 1000, color='gray', alpha=.12 if w.word_idx % 2 else .22)
        ax.text((w.start_ms + w.end_ms) / 2000, 830, w.word, ha='center', va='top', fontsize=8)
axes[-1].set_xlabel('seconds')
fig.suptitle(f'"{sentence}"   (speaker {spk}; {main})', y=0.995)
fig.tight_layout()
plt.show()
