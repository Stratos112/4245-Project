# Section 4 (Data). One block per notebook code cell, split by the "# %% [CELL n]" markers.
# Reuses from earlier sections: torch, device, CTC, TIMIT_PHONES, vocab_list, phone2id, V.
# Assumes the notebook's working directory is 545/ (data lives in 545/data/{TRAIN,TEST,DOC}).


# %% [CELL 1]  4.1  Config + imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torchaudio
from pathlib import Path

DATA_ROOT = Path('data')
SR, WIN, HOP = 16000, 160, 80           # 16 kHz audio; 10 ms window, 5 ms hop  ->  200 frames per second (Graves et al. 2006)
N_MFCC, N_MELS = 12, 26                 # 12 MFCCs from 26 mel filter-bank channels (+ log-energy and first derivatives = 26 features)


# %% [CELL 2]  4.1  Readers for TIMIT's files
def read_sphere(path):
    """TIMIT .WAV files are NIST SPHERE, not RIFF: a 1024-byte text header, then raw int16 samples."""
    raw = Path(path).read_bytes()
    hdr_len = int(raw[8:16])                                   # line 2 of the header is its own length
    hdr = {}
    for line in raw[:hdr_len].decode().splitlines()[2:]:
        if line.strip() == 'end_head': break
        key, _, val = line.split(None, 2)
        hdr[key] = val
    assert hdr['sample_byte_format'] == '01' and int(hdr['sample_rate']) == SR     # little-endian, 16 kHz
    samples = np.frombuffer(raw, dtype='<i2', count=int(hdr['sample_count']), offset=hdr_len)
    return torch.from_numpy(samples.astype(np.float32) / 32768.0)                 # (n_samples,) in [-1, 1]

def read_phn(path):
    """'start end phone' per line, in samples  ->  [(start, end, phone), ...]"""
    return [(int(s), int(e), p) for s, e, p in (l.split() for l in Path(path).read_text().splitlines())]

def read_wrd(path):
    return [(int(s), int(e), w) for s, e, w in (l.split() for l in Path(path).read_text().splitlines())]

def read_txt(path):
    return Path(path).read_text().split(None, 2)[2].strip()    # drops the two leading sample indices


# %% [CELL 3]  4.1  Build a manifest: one row per utterance
rows = []
for split in ['TRAIN', 'TEST']:
    for phn in sorted((DATA_ROOT / split).glob('*/*/*.PHN')):
        spk = phn.parent
        rows.append(dict(split=split.lower(), dialect=spk.parent.name, speaker=spk.name, sex=spk.name[0],
                         sent=phn.stem, kind=phn.stem[:2], stem=str(phn.with_suffix('')),
                         has_wav=phn.with_suffix('.WAV').exists()))
manifest = pd.DataFrame(rows)
manifest['utt'] = manifest.speaker + '_' + manifest.sent

print(manifest.groupby(['split', 'kind']).size().unstack().rename_axis(index=None, columns=None), '\n')
print(manifest.groupby('split').agg(utterances=('utt', 'size'), speakers=('speaker', 'nunique'),
                                    dialects=('dialect', lambda d: ' '.join(sorted(d.unique())))).rename_axis(None), '\n')
print("labels with no audio:", manifest.loc[~manifest.has_wav, 'utt'].tolist())
manifest = manifest[manifest.has_wav].reset_index(drop=True)
manifest = manifest[manifest.kind != 'SA'].reset_index(drop=True)


# %% [CELL 4]  Intuition: a toy utterance as audio, with its phone boundaries
# Self-contained (needs only TOY_UTTS from the toy data), so it can sit in section 3 ahead of section 4.
import numpy as np
import matplotlib.pyplot as plt

toy_id = 'SX235'                                             # "I itemize all accounts in my agency."  (has the repeated 'ay ay')
toy_text, toy_spec = TOY_UTTS[toy_id]
toy_phones, toy_frames = zip(*(tok.split(':') for tok in toy_spec.split()))
toy_frames = np.array(toy_frames, dtype=int)
edges = np.concatenate([[0], np.cumsum(toy_frames)]) * 0.005  # frames -> seconds (one frame = 5 ms hop)

# TIMIT .WAV files are NIST SPHERE: a 1024-byte text header, then raw 16 kHz int16 samples.
toy_wav = np.fromfile('data/TRAIN/DR2/MJMA0/SX235.WAV', dtype='<i2', offset=1024) / 32768
print(f'{toy_id}: "{toy_text}"')
print(f"{len(toy_phones)} phones over {toy_frames.sum()} frames = {edges[-1]:.2f} s  (audio: {len(toy_wav) / 16000:.2f} s)")

fig, ax = plt.subplots(figsize=(11, 2.6))
ax.plot(np.arange(len(toy_wav)) / 16000, toy_wav, lw=0.4, color='#1f5fa8')
for start, end, p in zip(edges[:-1], edges[1:], toy_phones):
    ax.axvline(start, color='#bbbbbb', lw=0.6)
    ax.text((start + end) / 2, 1.02, p, ha='center', va='bottom', fontsize=7, transform=ax.get_xaxis_transform())
ax.set_xlim(0, edges[-1]); ax.set_xlabel('seconds'); ax.set_yticks([])
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
plt.show()


# %% [CELL 5]  4.1  What do the targets look like across the whole set?
labels = {u: read_phn(s + '.PHN') for u, s in zip(manifest.utt, manifest.stem)}
manifest['n_phones']  = [len(labels[u]) for u in manifest.utt]
manifest['n_repeats'] = [sum(a[2] == b[2] for a, b in zip(labels[u], labels[u][1:])) for u in manifest.utt]
manifest['n_frames']  = [labels[u][-1][1] // HOP + 1 for u in manifest.utt]       # frames the feature extractor will produce

print(manifest[['n_frames', 'n_phones', 'n_repeats']].describe().loc[['min', 'mean', 'max']].round(1))
print(f"\nutterances with an adjacent repeated phone: {(manifest.n_repeats > 0).sum()} of {len(manifest)}")
print(f"tightest frames-per-phone ratio: {(manifest.n_frames / manifest.n_phones).min():.1f}   "
      f"T >= L + R always holds: {bool((manifest.n_frames >= manifest.n_phones + manifest.n_repeats).all())}")

counts = pd.Series([p for u in labels for _, _, p in labels[u]]).value_counts()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3), constrained_layout=True)
a1.scatter(manifest.n_phones, manifest.n_frames, s=6, alpha=0.4, color='#1f5fa8')
a1.plot([0, 80], [0, 80], color='#888888', lw=1); a1.text(40, 30, 'T = L (impossible below this)', color='#666666', fontsize=8)
a1.set_xlabel('L: phones'); a1.set_ylabel('T: frames')
a2.bar(range(len(counts)), counts.values, color='#9ec3e6'); a2.set_xticks(range(len(counts))[::3]); a2.set_xticklabels(counts.index[::3], fontsize=7)
a2.set_xlabel('phone (by frequency)'); a2.set_ylabel('count')
for a in (a1, a2):
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
plt.show()


# %% [CELL 6]  4.1  Validation split (Graves et al. 2005/2006)
# SA was already dropped when the manifest was built, leaving 3696 train / 1344 test utterances. As in the papers,
# 184 of the training utterances (5%) are chosen at random for early stopping. Random utterances, not speakers.
N_VAL   = 184
rng = np.random.default_rng(545)
val_idx = rng.choice(manifest.index[manifest.split == 'train'], size=N_VAL, replace=False)
manifest['part'] = np.where(manifest.split == 'test', 'test', np.where(manifest.index.isin(val_idx), 'val', 'train'))
print(manifest.groupby('part').agg(utterances=('utt', 'size'), speakers=('speaker', 'nunique'), frames=('n_frames', 'sum')))


# %% [CELL 7]  4.2  MFCC extraction (Graves et al. 2006)
# "10ms frames, overlapped by 5ms, using 12 MFCCs from 26 filter-bank channels. The log-energy was also included,
#  along with the first derivatives of all coefficients, giving a vector of 26 coefficients per frame in total."
N_FFT = 256     # not in the paper: the FFT is zero-padded from the 160-sample window up to the next power of two
mfcc_tf = torchaudio.transforms.MFCC(sample_rate=SR, n_mfcc=N_MFCC + 1,                  # +1 because c0 comes back too; we drop it
                                     melkwargs=dict(n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MELS))

def extract_features(wav):
    """(n_samples,) -> (T, 26): c1..c12, log-energy, and the first derivative of each of those 13, one row per 5 ms hop."""
    mfcc = mfcc_tf(wav)[1:]                                                              # (12, T)  c1..c12
    frames = torch.nn.functional.pad(wav[None, None], (WIN // 2, WIN // 2), mode='reflect')[0, 0].unfold(0, WIN, HOP)
    log_e = frames.pow(2).sum(-1).clamp_min(1e-10).log()[None]                           # (1, T)   same frames as the MFCCs (centred)
    base = torch.cat([mfcc, log_e])                                                      # (13, T)
    return torch.cat([base, torchaudio.functional.compute_deltas(base)]).T.contiguous()  # (T, 26)

# The same SX235 utterance as the toy-set plot, now read through the manifest (also used by the next cells)
row = manifest[manifest.utt == 'MJMA0_SX235'].iloc[0]
wav = read_sphere(row.stem + '.WAV')
phn = read_phn(row.stem + '.PHN')

f = extract_features(wav)
print("features:", tuple(f.shape), "| frames from audio:", len(wav) // HOP + 1, "| frames promised by the labels:", phn[-1][1] // HOP + 1)


# %% [CELL 8]  4.2  Do the features line up with the phone labels?
fig, ax = plt.subplots(figsize=(11, 3))
z = ((f - f.mean(0)) / f.std(0))[:, :12]           # c1..c12, each z-scored (columns 0-11; column 12 is the log-energy)
ax.imshow(z.T.numpy(), aspect='auto', origin='lower', cmap='RdBu_r', vmin=-2.5, vmax=2.5, extent=[0, f.shape[0] * HOP / SR, 1, 13])
for s, e, p in phn:
    ax.axvline(s / SR, color='#555555', lw=0.5)
    ax.text((s + e) / 2 / SR, 1.02, p, ha='center', va='bottom', fontsize=7, transform=ax.get_xaxis_transform())
ax.set_xlabel('seconds'); ax.set_ylabel('MFCC coefficient (c1-c12)')
plt.show()


# %% [CELL 9]  4.2  Features for every utterance, then normalise with TRAIN statistics only
import time
t0 = time.time()
# Some utterances have audio past the last labelled sample (usually under a frame, a few up to ~1.6 s). Trim to the labels so
# every feature frame has a label: T from the audio and T from the .PHN file now agree exactly.
raw_feats = {u: extract_features(read_sphere(s + '.WAV')[:labels[u][-1][1]]) for u, s in zip(manifest.utt, manifest.stem)}
print(f"{len(raw_feats)} utterances in {time.time() - t0:.1f}s,  {sum(len(v) for v in raw_feats.values()) * 26 * 4 / 1e6:.0f} MB")

assert all(len(raw_feats[u]) == n for u, n in zip(manifest.utt, manifest.n_frames)), "feature frames != label frames"
train_cat = torch.cat([raw_feats[u] for u in manifest.loc[manifest.part == 'train', 'utt']])
feat_mean, feat_std = train_cat.mean(0), train_cat.std(0)
feats = {u: (v - feat_mean) / feat_std for u, v in raw_feats.items()}
check = torch.cat([feats[u] for u in manifest.loc[manifest.part == 'train', 'utt']])
print("train after normalising: mean", check.mean().abs().item().__round__(4), " std", check.std().item().__round__(3))


# %% [CELL 10]  4.3  Phoneme encoding: the targets, the frame labels, and the 39-phone folding for scoring
def encode(utt, T):
    """-> (ids of the phone sequence [CTC target], one phone id per frame [CE baseline], boundaries in ms [evaluation])"""
    segs = labels[utt]
    ids  = torch.tensor([phone2id[p] for _, _, p in segs])
    starts = np.array([s for s, _, _ in segs])
    centers = np.arange(T) * HOP                                         # frame t is centred on sample t * HOP
    frame_ids = ids[torch.from_numpy(np.clip(np.searchsorted(starts, centers, side='right') - 1, 0, None))]
    bounds_ms = torch.tensor([s / SR * 1000 for s, _, _ in segs])
    return ids, frame_ids, bounds_ms

# Train and decode on all 61 phones; fold down to 39 (Lee & Hon 1989) only when computing PER.
FOLD_39 = {'ao': 'aa', 'ax': 'ah', 'ax-h': 'ah', 'axr': 'er', 'hv': 'hh', 'ix': 'ih', 'el': 'l', 'em': 'm', 'en': 'n',
           'nx': 'n', 'eng': 'ng', 'zh': 'sh', 'ux': 'uw', 'q': None,                     # q is deleted outright
           **{c: 'sil' for c in ['pcl', 'tcl', 'kcl', 'bcl', 'dcl', 'gcl', 'h#', 'pau', 'epi']}}
phones39 = sorted({FOLD_39.get(p, p) for p in TIMIT_PHONES} - {None})
assert len(phones39) == 39
fold_table = torch.tensor([0] + [-1 if FOLD_39.get(p, p) is None else 1 + phones39.index(FOLD_39.get(p, p)) for p in TIMIT_PHONES])
# fold_table[id61] -> id39 (blank stays 0, deleted phones -> -1)

ids, frame_ids, bounds_ms = encode(row.utt, len(f))
print("61-phone target:", ids[:12].tolist(), "...", f"({len(ids)} phones)")
print("   as phones   :", ' '.join(vocab_list[i] for i in ids[:12]))
print("39-phone target:", ' '.join((['<blank>'] + phones39)[i] for i in fold_table[ids[:12]].tolist()))
print("frame labels   :", frame_ids.shape, "-> first 20:", ' '.join(vocab_list[i] for i in frame_ids[:20]))
print("boundaries (ms):", [round(b) for b in bounds_ms[:6].tolist()], "...")


# %% [CELL 11]  4.3  Dataset + collate: padded batches in the shapes the model and CTC want
class TimitDataset(torch.utils.data.Dataset):
    def __init__(self, part):
        self.utts = manifest.loc[manifest.part == part, 'utt'].tolist()
    def __len__(self):
        return len(self.utts)
    def __getitem__(self, i):
        u = self.utts[i]
        x = feats[u]
        ids, frame_ids, bounds_ms = encode(u, len(x))
        return dict(utt=u, x=x, ids=ids, frame_ids=frame_ids, bounds_ms=bounds_ms)

def collate(batch):
    pad = torch.nn.utils.rnn.pad_sequence
    return dict(
        utts        = [b['utt'] for b in batch],
        x           = pad([b['x'] for b in batch], batch_first=True),                          # (B, T_max, 39)
        in_lengths  = torch.tensor([len(b['x']) for b in batch]),
        targets     = pad([b['ids'] for b in batch], batch_first=True, padding_value=0),       # (B, L_max)   CTC
        tar_lengths = torch.tensor([len(b['ids']) for b in batch]),
        frame_ids   = pad([b['frame_ids'] for b in batch], batch_first=True, padding_value=-100),   # (B, T_max)  CE; -100 = ignore
        bounds_ms   = [b['bounds_ms'] for b in batch],
    )

train_ds, val_ds, test_ds = (TimitDataset(p) for p in ('train', 'val', 'test'))
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate)
print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)} utterances,  {len(train_loader)} train batches of 16")


# %% [CELL 12]  4.3  One batch, end to end: does it plug into the loss from section 2?
torch.manual_seed(545)
batch = next(iter(train_loader))
for k in ('x', 'in_lengths', 'targets', 'tar_lengths', 'frame_ids'):
    print(f"{k:12s} {tuple(batch[k].shape)}  {batch[k].dtype}")

B, T_b, _ = batch['x'].shape
fake_log_probs = torch.randn(T_b, B, V).log_softmax(-1).to(device)       # stands in for the biLSTM until section 5
mine = CTC(fake_log_probs, batch['targets'], batch['in_lengths'], batch['tar_lengths'])
ref  = torch.nn.functional.ctc_loss(fake_log_probs, batch['targets'].to(device), batch['in_lengths'].to(device),
                                    batch['tar_lengths'].to(device), blank=0, reduction='none')
print(f"\nCTC on a real batch with fake log_probs: {mine.mean().item():.1f} mean per utterance (torch {ref.mean().item():.1f}) |",
      'They match!' if torch.allclose(mine, ref, rtol=1e-4, atol=1e-3) else 'They dont match...')
