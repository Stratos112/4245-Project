# 4.10b  Why is the full run so much worse than the screen? Same code, same cache: where do the numbers diverge?
scr = set(SCREEN_UIDS)

# 1. the same configuration, split by whether the utterance was in the screening sample
for n in ['yin_800', 'pyin_f640']:
    if not have_all(n, ALL_UIDS):
        continue
    T = raw_full[n] if n in raw_full else word_table(n, ALL_UIDS)
    s = T.uid.isin(scr)
    print(f'{n}: no pitch {100 * T.f0_hz[s].isna().mean():.1f}% in screened utterances, {100 * T.f0_hz[~s].isna().mean():.1f}% in the rest')

# 2. loudness: share of words far below the speaker's level, screened vs rest
R = tracks('rms', ALL_UIDS)
Tw = raw_full['yin_800'] if 'yin_800' in raw_full else word_table('yin_800', ALL_UIDS)
s = Tw.uid.isin(scr)
print(f'words with rms_db < -60: {100 * (Tw.rms_db[s] < -60).mean():.1f}% screened, {100 * (Tw.rms_db[~s] < -60).mean():.1f}% rest')

# 3. do the cached frame counts match the audio? (a sample of utterances per configuration and speaker)
rows = []
for n in ['rms', 'yin_800', 'yin_600', 'pyin_f640', 'pyin_base']:
    for spk in SPEAKERS:
        d, _ = load_cache(n, spk)
        if not d:
            continue
        us = sorted(d)[::max(1, len(d) // 40)]
        k = 'db' if n == 'rms' else 'f0'
        rows.append((n, spk, len(d), sum(len(d[u][k]) != sf.info(path_of[u]).frames // HOP + 1 for u in us), len(us)))
chk = pd.DataFrame(rows, columns=['config', 'speaker', 'utts cached', 'wrong length', 'checked'])
print(chk.assign(r=chk['wrong length'].astype(str) + '/' + chk['checked'].astype(str)).pivot(index='speaker', columns='config', values='r').to_string())
