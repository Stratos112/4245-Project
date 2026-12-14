# Re-align the one utterance MFA failed on (0017_001511) and patch it into the full-run shard.
# Needs the notebook's earlier cells (manifest, ALIGN_DIR, ALIGN_COLS, words_of, shard_path, save_shard); imports the rest itself.
import shutil, subprocess, tempfile
from pathlib import Path
import pandas as pd
from praatio import textgrid

FIX_UID = '0017_001511'
fix = manifest[manifest.uid == FIX_UID].iloc[0]
assert shutil.which('mfa'), 'mfa not found on PATH: activate the conda env that has montreal-forced-aligner'

# a fresh local temp folder with a real copy of the wav
tmp = Path(tempfile.mkdtemp(prefix='mfa_fix_'))
(tmp / 'corpus').mkdir()
shutil.copy(fix.path, tmp / 'corpus' / f'{FIX_UID}.wav')
(tmp / 'corpus' / f'{FIX_UID}.lab').write_text(' '.join(words_of(fix.text)))

# the default beam (10, retry 40) is what gave up on this utterance; a wider beam goes in a config file, not as command-line flags
(tmp / 'wide_beam.yaml').write_text('beam: 100\nretry_beam: 400\n')
cmd = ['mfa', 'align', '--clean', '--single_speaker', '--output_format', 'long_textgrid',
       '--config_path', str(tmp / 'wide_beam.yaml'),
       str(tmp / 'corpus'), 'english_us_arpa', 'english_us_arpa', str(tmp / 'out')]
print(' '.join(cmd))
r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print('exit status', r.returncode)
print(r.stdout[-2500:] or '(no output captured)')

tg = tmp / 'out' / f'{FIX_UID}.TextGrid'
assert tg.exists(), f'MFA wrote no TextGrid for {FIX_UID}: see the output above'

grid = textgrid.openTextgrid(str(tg), includeEmptyIntervals=False)           # drops the silence intervals
tier = grid.getTier(next(n for n in grid.tierNames if n.endswith('words')))
new = pd.DataFrame([(FIX_UID, i, iv.label, iv.start * 1000, iv.end * 1000) for i, iv in enumerate(tier.entries)], columns=ALIGN_COLS)
assert new.word.tolist() == words_of(fix.text), new.word.tolist()           # same words, same order as every other utterance
assert new[['start_ms', 'end_ms']].notna().all().all() and (new.end_ms > new.start_ms).all()

shard = pd.read_csv(shard_path('full', 'mfa', fix.speaker))
assert shard.loc[shard.uid == FIX_UID, 'start_ms'].isna().all()            # only replace the rows that were NaN
shard = (pd.concat([shard[shard.uid != FIX_UID], new], ignore_index=True)
           .sort_values(['uid', 'word_idx'], kind='stable').reset_index(drop=True))
save_shard(shard.itertuples(index=False), 'full', 'mfa', fix.speaker)
print(new.round(1).to_string(index=False))
print('patched', shard_path('full', 'mfa', fix.speaker), '- copy it back to data/full/mfa/ in the repo; NaN rows left:', int(shard.start_ms.isna().sum()))
