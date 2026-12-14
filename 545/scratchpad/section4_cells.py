# Section 4, remaining cells. One block per notebook code cell, split by the "# %% [CELL n]" markers.
# Paste order: CELL 1 goes at the end of 4.1 (after the stats cell), CELLs 2-4 into 4.2, CELLs 5-6 into 4.3.
# Needs from earlier in the notebook: torch, device, np, pd, plt, torchaudio, CTC, TIMIT_PHONES, vocab_list, phone2id, V,
# SR/WIN/HOP/N_MFCC/N_MELS, read_sphere, read_phn, and (from the 4.1 stats cell) manifest with n_frames/n_phones, and labels.
# The notebook's working directory must be 545/.


# %% [CELL 1]  4.1  Validation split
# 184 of the training utterances (5% of 3,696) are chosen at random for early stopping, as in Graves et al.
# Random utterances, not speakers, so a speaker can appear in both train and validation.
N_VAL   = 184
rng     = np.random.default_rng(545)
val_idx = rng.choice(manifest.index[manifest.split == 'train'], size=N_VAL, replace=False)
manifest['part'] = np.where(manifest.split == 'test', 'test', np.where(manifest.index.isin(val_idx), 'val', 'train'))
print(manifest.groupby('part').agg(utterances=('utt', 'size'), speakers=('speaker', 'nunique'), frames=('n_frames', 'sum')))


# %% [CELL 2]  4.2  MFCC extractor
# Graves et al. 2006: "10ms frames, overlapped by 5ms, using 12 MFCCs from 26 filter-bank channels. The log-energy was also
# included, along with the first derivatives of all coefficients, giving a vector of 26 coefficients per frame in total."
N_FFT = 256     # not in the paper: the FFT is zero-padded from the 160-sample window up to the next power of two
mfcc_tf = torchaudio.transforms.MFCC(sample_rate=SR, n_mfcc=N_MFCC + 1,                  # +1 because c0 comes back too; we drop it
                                     melkwargs=dict(n_fft=N_FFT, win_length=WIN, hop_length=HOP, n_mels=N_MELS))

def extract_features(wav):
    """(n_samples,) -> (T, 26): c1..c12, log-energy, and the first derivative of each of those 13, one row per 5 ms hop."""
    mfcc = mfcc_tf(wav)[1:]                                                              # (12, T)  c1..c12
    frames = torch.nn.functional.pad(wav[None, None], (WIN // 2, WIN // 2), mode='reflect')[0, 0].unfold(0, WIN, HOP)
    log_e = frames.pow(2).sum(-1).clamp_min(1e-10).log()[None]                           # (1, T)   same centred frames as the MFCCs
    base = torch.cat([mfcc, log_e])                                                      # (13, T)
    return torch.cat([base, torchaudio.functional.compute_deltas(base)]).T.contiguous()  # (T, 26)

# The SX235 utterance from the toy set, read through the manifest (the next cells reuse these names)
row = manifest[manifest.utt == 'MJMA0_SX235'].iloc[0]
wav = read_sphere(row.stem + '.WAV')
phn = read_phn(row.stem + '.PHN')
f   = extract_features(wav)
print("features:", tuple(f.shape), "| frames from audio:", len(wav) // HOP + 1, "| frames promised by the labels:", phn[-1][1] // HOP + 1)


# %% [CELL 3]  4.2  Do the features line up with the phone labels?
fig, ax = plt.subplots(figsize=(11, 3))
z = ((f - f.mean(0)) / f.std(0))[:, :12]           # c1..c12, each z-scored (columns 0-11; column 12 is the log-energy)
ax.imshow(z.T.numpy(), aspect='auto', origin='lower', cmap='RdBu_r', vmin=-2.5, vmax=2.5, extent=[0, f.shape[0] * HOP / SR, 1, 13])
for s, e, p in phn:
    ax.axvline(s / SR, color='#555555', lw=0.5)
    ax.text((s + e) / 2 / SR, 1.02, p, ha='center', va='bottom', fontsize=7, transform=ax.get_xaxis_transform())
ax.set_xlabel('seconds'); ax.set_ylabel('MFCC coefficient (c1-c12)')
plt.show()


# %% [CELL 4]  4.2  Features for every utterance, normalised with TRAIN statistics only
import time
t0 = time.time()
# Some utterances have audio past the last labelled sample (usually less than a frame, a few up to ~1.6 s). Trim to the labels so
# every feature frame has a label: T from the audio and T from the .PHN file then agree exactly.
raw_feats = {u: extract_features(read_sphere(s + '.WAV')[:labels[u][-1][1]]) for u, s in zip(manifest.utt, manifest.stem)}
print(f"{len(raw_feats)} utterances in {time.time() - t0:.1f}s,  {sum(len(v) for v in raw_feats.values()) * 26 * 4 / 1e6:.0f} MB")

assert all(len(raw_feats[u]) == n for u, n in zip(manifest.utt, manifest.n_frames)), "feature frames != label frames"
train_utts = manifest.loc[manifest.part == 'train', 'utt']
train_cat  = torch.cat([raw_feats[u] for u in train_utts])
feat_mean, feat_std = train_cat.mean(0), train_cat.std(0)
feats = {u: (v - feat_mean) / feat_std for u, v in raw_feats.items()}
check = torch.cat([feats[u] for u in train_utts])
print(f"train after normalising: mean {check.mean().abs().item():.4f}  std {check.std().item():.3f}")


# %% [CELL 5]  4.3  Encoding: the CTC target, a label per frame, and the 39-phone folding for scoring
def encode(utt, T):
    """-> (ids of the phone sequence [CTC target], one phone id per frame [CE baseline], boundaries in ms [evaluation])"""
    segs = labels[utt]
    ids  = torch.tensor([phone2id[p] for _, _, p in segs])
    starts  = np.array([s for s, _, _ in segs])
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
# fold_table[id61] -> id39  (blank stays 0, deleted phones -> -1)

ids, frame_ids, bounds_ms = encode(row.utt, len(f))
print("61-phone target:", ids[:12].tolist(), "...", f"({len(ids)} phones)")
print("   as phones   :", ' '.join(vocab_list[i] for i in ids[:12]))
print("39-phone target:", ' '.join((['<blank>'] + phones39)[i] for i in fold_table[ids[:12]].tolist()))
print("frame labels   :", tuple(frame_ids.shape), "-> first 20:", ' '.join(vocab_list[i] for i in frame_ids[:20]))
print("boundaries (ms):", [round(b) for b in bounds_ms[:6].tolist()], "...")


# %% [CELL 6]  4.3  Dataset and collate: padded batches in the shapes the model and CTC want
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
        x           = pad([b['x'] for b in batch], batch_first=True),                                # (B, T_max, 26)
        in_lengths  = torch.tensor([len(b['x']) for b in batch]),
        targets     = pad([b['ids'] for b in batch], batch_first=True, padding_value=0),             # (B, L_max)   CTC
        tar_lengths = torch.tensor([len(b['ids']) for b in batch]),
        frame_ids   = pad([b['frame_ids'] for b in batch], batch_first=True, padding_value=-100),    # (B, T_max)   CE; -100 = ignore
        bounds_ms   = [b['bounds_ms'] for b in batch],
    )

train_ds, val_ds, test_ds = (TimitDataset(p) for p in ('train', 'val', 'test'))
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate)
print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)} utterances,  {len(train_loader)} train batches of 16")
