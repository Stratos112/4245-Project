# 4.10c  Is the cache bad, or the table built from it? And do the forked workers see what this process sees?
rng = np.random.RandomState(1)
rest = sorted(set(ALL_UIDS) - set(SCREEN_UIDS))
pick = [str(u) for u in sorted(rng.choice(rest, 40, replace=False))]
print('this process: HOP', HOP, '| SR', SR, '| SILENCE_DB', SILENCE_DB, '| MIN_VOICED', MIN_VOICED)

# A. recompute 40 utterances that were NOT screened (and 6 screened ones for pyin_base, ~3 s each), in this process, and compare with the cache
caches, rows = {}, []
jobs = [(u, n) for u in pick for n in ['rms', 'yin_800']] + [(u, n) for u in SCREEN_UIDS[::250] for n in ['rms', 'pyin_base']]
for u, n in jobs:
    y, sr = sf.read(path_of[u])
    if True:
        if (n, u[:4]) not in caches:
            caches[(n, u[:4])] = load_cache(n, u[:4])[0]
        fresh, cached = compute_one(y, CONFIGS[n]), caches[(n, u[:4])][u]
        k = 'db' if n == 'rms' else 'f0'
        a, b = fresh[k].astype(float), cached[k].astype(float)
        m = min(len(a), len(b))
        rows.append(dict(uid=u, config=n, audio_samples=len(y), sr=sr, fresh_len=len(a), cached_len=len(b),
                         same_values=bool(len(a) == len(b) and np.allclose(a, b, equal_nan=True, atol=1e-3)),
                         cached_min=np.nanmin(b), fresh_min=np.nanmin(a), cached_mean=np.nanmean(b), fresh_mean=np.nanmean(a)))
A = pd.DataFrame(rows)
print('\nA. fresh (this process) vs cached (workers), unscreened utterances:')
print(A.assign(same_length=A.cached_len == A.fresh_len).groupby('config').agg(utterances=('uid', 'size'), same_length=('same_length', 'sum'), identical=('same_values', 'sum')).to_string())
print(A[~A.same_values].head(8).round(2).to_string(index=False))


# B. what do forked workers see? (HOP / SR as they read them, and the audio they decode versus this process)
def _probe(i):
    y, sr = sf.read(path_of[pick[i % len(pick)]])
    return os.getpid(), HOP, SR, len(y), float(np.abs(y).mean())


with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context('fork')) as pool:
    out = list(pool.map(_probe, range(40)))
main = [(len(sf.read(path_of[pick[i % len(pick)]])[0]), float(np.abs(sf.read(path_of[pick[i % len(pick)]])[0]).mean())) for i in range(40)]
print(f'\nB. workers: {len({o[0] for o in out})} processes, HOP/SR seen: {sorted({(o[1], o[2]) for o in out})}, '
      f'audio decoded differently from this process in {sum(1 for o, m in zip(out, main) if (o[3], round(o[4], 8)) != (m[0], round(m[1], 8)))}/40 reads')
