# Section 6 (Audio Features), drafted as notebook cells. One "# %%" block per cell. Not yet in emotion_classification.ipynb.
# Needs from earlier cells: (imports: scipy.signal, scipy.fft, in the imports cell) SR, SPEAKERS, EMOTIONS, manifest_ok (4.1), manifest.split (3.x), and `same` / `sentence` / `spk` from 5.4 (for the plot).

# %% 6.1  Log-mel + MFCC per frame (the control input: what the BiLSTM would hear without the MIDI conversion)
# Zhou et al. (2022) Sec. 4.4: 25 ms window, 10 ms hop. 40 log-mel bins + 20 MFCCs, stacked into 60 numbers per frame.
N_FFT = WIN_A = 400                  # 25 ms at 16 kHz
HOP_A = 160                          # 10 ms
N_MELS, N_MFCC = 40, 20
AF_DIR = Path('data/full/audio_feats') / f'mel{N_MELS}_mfcc{N_MFCC}_n{N_FFT}_h{HOP_A}'   # the settings are in the folder name, so changing one never reuses stale files
AF_DIR.mkdir(parents=True, exist_ok=True)

# librosa.stft / librosa.feature.mfcc crash in numba/LLVM on the aarch64 dev machine (same as librosa.yin in section 4), so the
# spectrogram is plain numpy and the MFCC is scipy's DCT. These are the same steps librosa takes (checked against torch.stft in 6.2).
WINDOW = scipy.signal.get_window('hann', WIN_A, fftbins=True)        # periodic Hann, as librosa/torch use
MEL_FB = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS)      # (40, 201) triangular filters, Slaney scale (librosa default)

def power_spectrogram(y):
    """(n_frames, 201). Frame i is centred on i * 10 ms (the signal is zero-padded by half a window at both ends)."""
    y = np.pad(y, N_FFT // 2)
    n = 1 + (len(y) - N_FFT) // HOP_A
    frames = y[np.arange(N_FFT)[None] + HOP_A * np.arange(n)[:, None]] * WINDOW
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2

def audio_features(y):
    """(n_frames, 60): 40 log-mel (dB) then 20 MFCC. There are len(y) // 160 + 1 frames."""
    logmel = 10 * np.log10(np.maximum(power_spectrogram(y) @ MEL_FB.T, 1e-10))        # dB with a fixed reference, no per-utterance scaling: loudness is an emotion cue
    mfcc = scipy.fft.dct(logmel, axis=1, type=2, norm='ortho')[:, :N_MFCC]              # DCT of the log-mel (so the 20 are largely redundant with the 40, as the plan says)
    return np.concatenate([logmel, mfcc], axis=1).astype(np.float32)

def expected_frames(path):
    return sf.info(path).frames // HOP_A + 1

def build_speaker(spk):
    rows = manifest_ok[manifest_ok.speaker == spk]
    feats = []
    for r in rows.itertuples():
        f = audio_features(sf.read(r.path)[0])
        assert len(f) == expected_frames(r.path), (r.uid, len(f), expected_frames(r.path))
        feats.append(f.astype(np.float16))                           # half precision: 0.6 GB for the whole corpus instead of 1.2 GB (error checked in 6.2)
    tmp = AF_DIR / f'{spk}.tmp.npz'                                  # written then renamed, so an interrupted run never leaves a half file that a rerun trusts
    np.savez(tmp, x=np.concatenate(feats), uids=rows.uid.to_numpy(str), lens=np.array([len(f) for f in feats]))
    tmp.replace(AF_DIR / f'{spk}.npz')

def speaker_ok(spk):
    """A finished file for this speaker whose utterances all match the audio on disk (frame counts)."""
    p = AF_DIR / f'{spk}.npz'
    if not p.exists():
        return False
    z = np.load(p)
    rows = manifest_ok[manifest_ok.speaker == spk]
    return (list(z['uids']) == list(rows.uid)
            and all(n == expected_frames(path) for n, path in zip(z['lens'], rows.path)))

todo = [s for s in SPEAKERS if not speaker_ok(s)]
print(f'{len(SPEAKERS) - len(todo)} speakers cached, {len(todo)} to compute' + (f' (about {len(todo)} min)' if todo else ''))
for spk in tqdm(todo, desc='speakers'):
    build_speaker(spk)

# %% 6.2  Load everything, and normalize with training-set statistics
audio_feats = {}                                                     # uid -> (n_frames, 60) float16, raw
for spk in SPEAKERS:
    z = np.load(AF_DIR / f'{spk}.npz')
    for uid, a, b in zip(z['uids'], np.cumsum(z['lens']) - z['lens'], np.cumsum(z['lens'])):
        audio_feats[str(uid)] = z['x'][a:b]
assert set(audio_feats) == set(manifest_ok.uid)

train_uids = manifest_ok.loc[manifest_ok.split == 'train', 'uid']
n_fr = sum(len(audio_feats[u]) for u in train_uids)
A_MEAN = sum(audio_feats[u].sum(0, dtype=np.float64) for u in train_uids) / n_fr           # per feature, over every training frame
A_STD = np.sqrt(sum(((audio_feats[u] - A_MEAN) ** 2).sum(0) for u in train_uids) / n_fr)   # (validation and test never contribute)

def normalized(uid):
    return ((audio_feats[uid].astype(np.float32) - A_MEAN) / A_STD).astype(np.float32)

frames = np.array([len(a) for a in audio_feats.values()])
print(f'{len(audio_feats)} utterances, {frames.sum():,} frames ({frames.mean():.0f} per utterance, {frames.min()}-{frames.max()}), '
      f'{frames.mean() * 60:,.0f} numbers per utterance')
val = np.concatenate([normalized(u) for u in manifest_ok.loc[manifest_ok.split == 'val', 'uid']])
print(f'validation frames after normalizing: mean {val.mean():+.2f} (|per-feature mean| max {np.abs(val.mean(0)).max():.2f}), std {val.std():.2f}')
chk = manifest_ok.sample(20, random_state=SEED)
err = max(np.abs(audio_feats[r.uid].astype(np.float32) - audio_features(sf.read(r.path)[0])).max() for r in chk.itertuples())
print(f'largest float16 storage error on 20 utterances: {err:.3f} (the features have std {A_STD.min():.1f}-{A_STD.max():.1f}, so this is negligible)')

y_chk = sf.read(chk.iloc[0].path)[0]
ref = torch.stft(torch.tensor(y_chk, dtype=torch.float64), N_FFT, HOP_A, WIN_A, torch.hann_window(N_FFT, dtype=torch.float64), center=True,
                 pad_mode='constant', return_complex=True).abs().pow(2).T.numpy()
print(f'power spectrogram vs torch.stft: largest relative difference {np.abs(power_spectrogram(y_chk) - ref).max() / ref.max():.1e}')

# %% 6.3  Sanity plot: the same sentence in five emotions (normalized log-mel; MFCCs are a transform of it, so they are not drawn)
fig, axes = plt.subplots(len(EMOTIONS), 1, figsize=(10, 9), sharex=True, sharey=True)
for ax, (emo, r) in zip(axes, same.iterrows()):
    x = normalized(r.uid)[:, :N_MELS].T
    ax.imshow(x, origin='lower', aspect='auto', cmap='magma', vmin=-2.5, vmax=2.5,
              extent=[0, len(x.T) * HOP_A / SR, 0, 8000])
    ax.set_ylabel(f'{emo}\nHz')
axes[-1].set_xlabel('seconds')
fig.suptitle(f'"{sentence}"   (speaker {spk}; 40 log-mel bins, normalized with training statistics)', y=0.995)
fig.tight_layout()
plt.show()
