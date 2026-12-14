# Draft code cells for notebook section 5 (MIDI Conversion). One `# %%` block = one notebook cell.
# Code only. Assumes section 4 has run: `words` (data/full/prosody.csv plus the speaker-relative columns f0_st / rms_rel_db),
# `manifest_ok`, and the notebook's np, pd, plt, sf, tqdm, Path, SEED, EMOTIONS, SR, pretty_midi, Audio, display.

# %% 5.1  Words with no pitch (too little voiced signal) borrow it from their neighbours
words = words.sort_values(['uid', 'word_idx']).reset_index(drop=True)
words['pitch_filled'] = words.f0_st.isna()
words['pitch_st'] = (words.groupby('uid').f0_st
                          .transform(lambda s: s.interpolate(limit_direction='both'))   # between two voiced words: halfway; at an edge: copy the nearest
                          .fillna(0))                                                   # no voiced word at all: the speaker's median
print(f'{words.pitch_filled.mean():.1%} of words got a borrowed pitch, in {words.groupby("uid").pitch_filled.any().mean():.1%} of utterances')


# %% 5.2  Words -> notes: pitch -> semitone, time -> grid, loudness -> velocity
MIDDLE_C = 60                        # every speaker's own median pitch sits on middle C
GRID_MS = 62.5                       # one grid step = a 32nd note at 120 bpm (a typical 290 ms word is ~5 steps)
V_LO, V_HI = 20, 120                 # velocity range used (MIDI allows 1-127)

# loudness -> velocity: the 2nd-98th percentile of the training words fills V_LO..V_HI, so a few extreme words don't squash the rest
lo, hi = words.loc[words.split == 'train', 'rms_rel_db'].quantile([.02, .98])
words['pitch'] = np.clip(np.round(MIDDLE_C + words.pitch_st), 0, 127).astype(int)
words['vel'] = np.clip(np.round(V_LO + (V_HI - V_LO) * (words.rms_rel_db - lo) / (hi - lo)), 1, 127).astype(int)

# time -> grid steps. Onsets and offsets are rounded from the absolute times (so rounding error never accumulates along the utterance),
# then forced to stay in order: a note starts no earlier than the previous one ended and lasts at least one step
on_ms, off_ms = words.onset_ms.to_numpy() / GRID_MS, (words.onset_ms + words.dur_ms).to_numpy() / GRID_MS
first = (words.word_idx == 0).to_numpy()
on, off = np.zeros(len(words), int), np.zeros(len(words), int)
for i in range(len(words)):
    start = 0 if first[i] else off[i - 1]
    on[i] = max(int(round(on_ms[i])), start)
    off[i] = max(int(round(off_ms[i])), on[i] + 1)
words['on'], words['off'] = on, off
words['dur'] = words.off - words.on                                         # note length in steps
words['gap'] = words.on - np.where(first, 0, np.roll(words.off.to_numpy(), 1))   # rest before the note, in steps

notes = words[['uid', 'speaker', 'emotion', 'split', 'word_idx', 'pitch', 'on', 'dur', 'gap', 'vel', 'pitch_filled']]
print(notes.groupby('emotion')[['pitch', 'dur', 'gap', 'vel']].mean().round(2).loc[EMOTIONS])
print('velocity map: rms_rel_db', round(lo, 1), '->', V_LO, ',', round(hi, 1), '->', V_HI)


# %% 5.3  How much did the grid and the rounding change? (should be well under a word's length)
t_err = pd.concat([(notes.on * GRID_MS - words.onset_ms), ((notes.on + notes.dur) * GRID_MS - (words.onset_ms + words.dur_ms))])
print(f'time error (ms): median |err| {t_err.abs().median():.1f}, 99th percentile {t_err.abs().quantile(.99):.1f}, max {t_err.abs().max():.1f}')
print(f'pitch rounding: median |err| {(notes.pitch - MIDDLE_C - words.pitch_st).abs().median():.2f} semitones')
print(f'notes the 1-step minimum / ordering rule had to move: {int((np.round(on_ms) < notes.on).sum())} later start, {int((np.round(off_ms) <= notes.on).sum())} longer;',
      f'pitches outside the MIDI range: {int(((MIDDLE_C + words.pitch_st).round().lt(0) | (MIDDLE_C + words.pitch_st).round().gt(127)).sum())}')

# %% 5.4  Write .mid files (same sentence, five emotions) and listen to them
def utterance_to_midi(n, grid_ms=GRID_MS):
    """n: the notes of one utterance. Tempo is fixed at 120 bpm, so seconds in the file are real seconds."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(program=52)                                # choir aahs: a sustained, voice-like timbre
    for r in n.itertuples():
        inst.notes.append(pretty_midi.Note(velocity=int(r.vel), pitch=int(r.pitch),
                                           start=r.on * grid_ms / 1000, end=(r.on + r.dur) * grid_ms / 1000))
    pm.instruments.append(inst)
    return pm

MIDI_DIR = Path('data/full/midi_examples')
MIDI_DIR.mkdir(parents=True, exist_ok=True)
spk = '0011'
sentence = manifest_ok.loc[manifest_ok.uid == '0011_000001', 'text'].iloc[0]
same = manifest_ok[(manifest_ok.speaker == spk) & (manifest_ok.text == sentence)].set_index('emotion').loc[EMOTIONS]
notes_by_uid = {u: g for u, g in notes.groupby('uid')}
for emo, r in same.iterrows():
    pm = utterance_to_midi(notes_by_uid[r.uid])
    pm.write(str(MIDI_DIR / f'{r.uid}_{emo}.mid'))
    print(emo, r.uid)
    display(Audio(pm.synthesize(fs=22050), rate=22050))                      # plain sine-wave playback, no soundfont needed


# %% 5.5  Piano rolls of those five (pitch = height, length = duration, darkness = velocity)
fig, axes = plt.subplots(len(EMOTIONS), 1, figsize=(10, 9), sharex=True, sharey=True)
for ax, (emo, r) in zip(axes, same.iterrows()):
    for n in notes_by_uid[r.uid].itertuples():
        ax.broken_barh([(n.on * GRID_MS / 1000, n.dur * GRID_MS / 1000)], (n.pitch - .4, .8), color='C0',
                       alpha=.25 + .75 * n.vel / 127, hatch='//' if n.pitch_filled else None)
    ax.set(ylabel=emo)
    ax.grid(axis='y', alpha=.3)
axes[-1].set_xlabel('seconds')
fig.suptitle(f'"{sentence}"   (speaker {spk}; hatched = pitch borrowed from a neighbour)', y=0.995)
fig.tight_layout()
plt.show()


# %% 5.6  The representation the BiLSTM sees: one (pitch, duration, rest, velocity) row per word, and how small that is
FEATS = ['pitch', 'dur', 'gap', 'vel']
sequences = {u: g[FEATS].to_numpy(dtype=np.int16) for u, g in notes.groupby('uid')}      # uid -> (n_words, 4)

midi_numbers = np.mean([s.size for s in sequences.values()])
audio_numbers = ((manifest_ok.dur * 100).round() + 1).mean() * 60                       # ~frames x (40 log-mel + 20 MFCC)
print(f'{len(sequences)} sequences; {np.mean([len(s) for s in sequences.values()]):.1f} notes, {midi_numbers:.0f} numbers per utterance')
print(f'audio features: about {audio_numbers:,.0f} numbers per utterance -> {audio_numbers / midi_numbers:,.0f}x more than the MIDI')
