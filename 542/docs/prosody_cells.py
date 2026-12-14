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


# %% 4.2  pYIN pitch track (librosa) and frame energy
HOP = SR // 100                      # 10 ms hop = MFA's time grid; frame i is centred on i * 10 ms
FRAME = 1024                         # 64 ms analysis frame: two periods of the lowest pitch fit
F_MIN, F_MAX = 65, 800               # Hz: below the lowest male speaker, and high enough that excited peaks are not clipped (YIN's 600 Hz did)
MIN_VOICED = 3                       # a word needs >= 3 voiced frames (30 ms) to get a pitch
SILENCE_DB = 40                      # frames this far below the utterance's loudest frame count as silence


def pitch_track(y, sr=SR):
    """Return per-frame (f0_hz with NaN where unvoiced, voiced_prob, rms_db), all on the 10 ms grid."""
    f0, voiced, prob = librosa.pyin(y.astype(np.float32), fmin=F_MIN, fmax=F_MAX, sr=sr, frame_length=FRAME, hop_length=HOP)

    # energy on a 25 ms window around the same frame centres
    x = np.lib.stride_tricks.sliding_window_view(np.pad(y.astype(np.float64), FRAME // 2, mode='reflect'), FRAME)[::HOP][:len(f0)]
    mid = FRAME // 2
    rms_db = 20 * np.log10(np.maximum(np.sqrt(np.mean(x[:, mid - 200: mid + 200] ** 2, axis=1)), 1e-8))

    return np.where(voiced & (rms_db > rms_db.max() - SILENCE_DB), f0, np.nan), prob, rms_db


# %% 4.3  One word -> one row of features (pitch, duration, preceding pause, energy)
def word_features(words, f0, rms_db):
    """words: the MFA rows of one utterance (word_idx order). f0 / rms_db: frame tracks from pitch_track."""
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
    f0, _, db = pitch_track(y)
    t = np.arange(len(f0)) * 0.01
    ax.plot(t, f0, '.', ms=3, color='C0')
    ax.set(ylim=(50, 650), ylabel=f'{emo}\nF0 (Hz)')
    ax2 = ax.twinx()
    ax2.plot(t, db, color='C1', lw=1, alpha=.7)
    ax2.set(ylim=(-80, 0), ylabel='RMS (dB)')
    for w in mfa[mfa.uid == r.uid].itertuples():
        ax.axvspan(w.start_ms / 1000, w.end_ms / 1000, color='gray', alpha=.12 if w.word_idx % 2 else .22)
        ax.text((w.start_ms + w.end_ms) / 2000, 630, w.word, ha='center', va='top', fontsize=8)
axes[-1].set_xlabel('seconds')
fig.suptitle(f'"{sentence}"   (speaker {spk})', y=0.995)
fig.tight_layout()
plt.show()


# %% 4.5  Time it on a small batch before the full run
import os, time
sample = manifest_ok.sample(50, random_state=SEED)
t0 = time.perf_counter()
for r in sample.itertuples():
    y, _ = sf.read(r.path)
    f0, _, db = pitch_track(y)
    word_features(by_uid[r.uid], f0, db)
per_utt = (time.perf_counter() - t0) / len(sample)
n_jobs = min(len(SPEAKERS), os.cpu_count())
print(f'{per_utt * 1000:.0f} ms per utterance -> about {per_utt * len(manifest_ok) / 60:.0f} min for all {len(manifest_ok)} on one core, '
      f'{per_utt * len(manifest_ok) / 60 / n_jobs:.0f} min with {n_jobs} workers')


# %% 4.6  Full extraction: one file per speaker, speakers run in parallel (delete data/full/prosody_pyin/ to redo)
import multiprocessing, os, sys, time
from concurrent.futures import ProcessPoolExecutor, wait
from IPython.display import HTML, display

SERIAL = False                       # True: no worker processes, just the first unfinished speaker in this process (tells a worker problem from a slow pYIN)
PITCH = 'pyin'
PROSODY_DIR = Path(f'data/full/prosody_{PITCH}')
PROSODY_DIR.mkdir(parents=True, exist_ok=True)

todo = [spk for spk in SPEAKERS if not (PROSODY_DIR / f'{spk}.csv').exists()]
n_cpu = len(os.sched_getaffinity(0))                                       # cores this process may use (os.cpu_count() reports the whole machine)
n_workers = max(1, min(len(todo), n_cpu))

# shared with the forked workers; each worker only writes its own slot
slot = {spk: k for k, spk in enumerate(SPEAKERS)}
worker_pid = multiprocessing.Array('i', len(SPEAKERS), lock=False)
n_done = multiprocessing.Array('i', len(SPEAKERS), lock=False)
last_s = multiprocessing.Array('d', len(SPEAKERS), lock=False)            # seconds the last finished utterance took
started = multiprocessing.Array('d', len(SPEAKERS), lock=False)           # wall-clock time the current utterance started


def extract_speaker(spk, bar=None):
    k = slot[spk]
    worker_pid[k] = os.getpid()
    rows = []
    for r in manifest_ok[manifest_ok.speaker == spk].itertuples():
        started[k] = time.time()
        y, _ = sf.read(r.path)
        f0, _, db = pitch_track(y)
        rows += word_features(by_uid[r.uid], f0, db)
        last_s[k] = time.time() - started[k]
        n_done[k] += 1
        if bar is not None:
            bar.update(1)
    tmp = PROSODY_DIR / f'{spk}.tmp'
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(PROSODY_DIR / f'{spk}.csv')                  # a finished file is never half-written, so a re-run can skip it
    return spk


def cpu_seconds(pid):
    """CPU time a process has used so far (Linux). If this stops rising while wall time passes, the process is blocked, not computing."""
    try:
        f = open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf('SC_CLK_TCK')
    except (OSError, IndexError, ValueError):
        return float('nan')


def status_text(futures, t0, prev):
    now, dt = time.time(), time.time() - prev.get('t', t0)
    total, done = int(manifest_ok.speaker.isin(todo).sum()), sum(n_done[slot[s]] for s in todo)
    rate = done / max(now - t0, 1e-9)
    eta = f'{(total - done) / rate / 60:.0f} min' if done else '?'
    lines = [f'elapsed {now - t0:5.0f} s | {done}/{total} utterances | {rate:.2f} utt/s | ETA {eta} | load average {os.getloadavg()[0]:.1f} on {n_cpu} usable cpus',
             f'{"speaker":8}{"pid":>8}{"done":>12}{"last utt":>10}{"current utt":>13}{"cpu s":>9}  state']
    for spk in todo:
        k = slot[spk]; pid = worker_pid[k]; fut = futures[spk]
        cpu = cpu_seconds(pid) if pid else float('nan')
        if fut.done():
            state = 'finished' if fut.exception() is None else 'FAILED: ' + repr(fut.exception())
        elif not pid:
            state = 'queued (all cores busy)'
        else:
            gained = cpu - prev.get(spk, cpu)
            state = 'running' if gained > 0.2 * dt or now - t0 < 10 else 'NO CPU USE since last refresh: blocked, not computing'
        prev[spk] = cpu
        cur = f'{now - started[k]:.0f} s' if pid and not fut.done() else '-'
        lines.append(f'{spk:8}{pid:>8}{n_done[k]:>6}/{int((manifest_ok.speaker == spk).sum()):<5}{last_s[k]:>9.2f}s{cur:>13}{cpu:>9.0f}  {state}')
    if now - t0 > 60 and done == 0:
        lines.append('no utterance has finished after 60 s. cpu s rising = pYIN is just slow (see "current utt"); cpu s flat = workers are blocked (try SERIAL = True)')
    prev['t'] = now
    return '\n'.join(lines)


if todo:
    import librosa, numba
    print(f'python {sys.version.split()[0]} | librosa {librosa.__version__} | numba {numba.__version__}')
    print(f'cpus usable by this process: {n_cpu} (machine reports {os.cpu_count()}) | load average now: {os.getloadavg()[0]:.1f}')
    print(f'speakers still to do: {todo} -> {"serial, in this process: " + todo[0] if SERIAL else str(n_workers) + " worker process(es)"}')
    print('thread settings:', {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']})
    try:
        from threadpoolctl import threadpool_info
        print('thread pools already loaded:', [(i['internal_api'], i['num_threads']) for i in threadpool_info()])
    except ImportError:
        print('threadpoolctl not installed (pip install threadpoolctl) to list the BLAS / OpenMP thread pools')
    if 'torch' in sys.modules:
        print('note: torch is loaded in this process. Forking after torch has started its thread pool is a known cause of hung workers; SERIAL = True rules the workers out')

    t0 = time.time()
    if SERIAL:
        with tqdm(total=int((manifest_ok.speaker == todo[0]).sum()), desc=f'speaker {todo[0]}') as bar:
            extract_speaker(todo[0], bar)
        print(f'{(time.time() - t0) / n_done[slot[todo[0]]] * 1000:.0f} ms per utterance')
    else:
        handle, prev = display(HTML(''), display_id=True), {}
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context('fork')) as pool:
            futures = {spk: pool.submit(extract_speaker, spk) for spk in todo}
            while True:
                _, pending = wait(futures.values(), timeout=5)
                handle.update(HTML('<pre>' + status_text(futures, t0, prev) + '</pre>'))
                if not pending:
                    break
        for f in futures.values():
            f.result()                                       # re-raise a worker's error here, if there was one
        print(f'done in {(time.time() - t0) / 60:.1f} min')

if SERIAL and len(todo) > 1:
    print('SERIAL mode did one speaker; set SERIAL = False and run again for the rest')
else:
    words = pd.concat([pd.read_csv(PROSODY_DIR / f'{spk}.csv', keep_default_na=False, na_values=['']) for spk in SPEAKERS],
                      ignore_index=True)
    words = words.merge(manifest_ok[['uid', 'speaker', 'emotion', 'split']], on='uid')
    #assert len(words) == len(mfa)
    print(words.shape)
    words.head()


# %% 4.7  Relative pitch and loudness: each speaker's own train-split median is the zero point
ref = words[words.split == 'train'].groupby('speaker').agg(f0_ref=('f0_hz', 'median'), db_ref=('rms_db', 'median'))
words = words.drop(columns=[c for c in ['f0_ref', 'db_ref', 'f0_st', 'rms_rel_db'] if c in words]).join(ref, on='speaker')
words['f0_st'] = 12 * np.log2(words.f0_hz / words.f0_ref)           # semitones above / below the speaker's median
words['rms_rel_db'] = words.rms_db - words.db_ref
words.to_csv(f'data/full/prosody_{PITCH}.csv', index=False)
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
