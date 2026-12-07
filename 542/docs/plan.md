# CS 542 — Plan

## Strategy
Convert prosodic features (pitch → MIDI note, duration → note length, energy → velocity) into MIDI token sequences, then classify emotion from those sequences. The key framing: same transcript spoken in different emotions produces different "music" — the MIDI representation makes that learnable.

**Unit of measurement: one word = one note.** Pitch = median F0 over the word, duration = word duration, velocity = RMS energy. ESD utterances average ~6 words / ~2.7 s, so sequences are short (~6 notes). Phones, syllables and vowel nuclei were considered and deferred (phones need MFA, unvoiced phones have no F0, and per-phone duration needs normalization). Raw 10 ms frames are not notes.

**Word boundaries: ESD does NOT provide word-level timestamps** (each speaker folder has only `00XX.txt` with `id<TAB>text<TAB>emotion`, plus wavs). Forced alignment is therefore required, and the 545 aligner is no longer optional. Compare three aligners on the same utterances:
1. **WhisperX** (uses wav2vec2 for alignment)
2. **Montreal Forced Aligner (MFA)**
3. **545 aligner** (BiLSTM + CTC)

Pick the winner with a graph comparing the three (e.g. boundary agreement / duration distributions) plus ~5 listened-to samples of each. The final choice may be partly subjective; say so in the write-up.

Classifier: **BiLSTM** over the MIDI note sequences (padding/masking).

Control: the same BiLSTM on **frame-level audio features**, modelled on Zhou et al. (2022) Sec. 4.4 (frame-level features with a 25 ms window / 10 ms hop, an LSTM layer, a 256-unit ReLU layer with dropout, and a 5-way softmax; 89.0% English accuracy on their partition). Features: 40-bin log-mel + 20 MFCCs per frame (librosa), stacked into 60 dims × ~270 frames and normalized with training-set statistics. MFCCs are a DCT of the log-mel, so they are largely redundant and are stacked into one input rather than run as separate arms. The MIDI-vs-audio gap measures what is lost in the conversion (timbre, voice quality, anything MIDI never had), which answers research questions 1 and 2. Size contrast: ~19 numbers per utterance for MIDI vs ~11,000 for the audio features (~600x).

Dropped: HMM-per-emotion classifier, the logistic-regression baseline, the continuous F0/energy control, and any other models/layers discussed earlier.

Dataset: ESD, English speakers 0011–0020. Same sentences per speaker per emotion → text can't leak the answer. **Keep all 5 emotions** (Angry, Happy, Neutral, Sad, Surprise); no merging (chance = 20%). **Split: Zhou et al. (2022) partition** per speaker-emotion set (first 20 utterances val, next 30 test, remaining 300 train; 15,000 / 1,000 / 1,500 overall). All 10 speakers appear in every split, so results are for *seen* speakers; say so in the write-up. Encode pitch relative to each speaker's own median (label-free) so the MIDI is not dominated by absolute pitch. **Stretch goal:** train on 8 speakers and test on 2 hidden speakers as a single sanity run (Limitations / Future Work).

Research question 3 is measured two ways: accuracy against utterance length, and accuracy against distance from a speaker's neutral prosody.

## TODO
- [x] Download and explore ESD; confirm timestamp format and emotion labels (no word timestamps; 5 emotions)
- [ ] Run WhisperX, MFA and the 545 aligner on ESD; compare (graph + ~5 samples each); pick one
- [ ] Build prosody extraction pipeline: pitch (YIN or pYIN), energy, duration per word
- [ ] Build MIDI conversion: pitch → nearest semitone, duration → grid quantization, energy → velocity
- [ ] Implement BiLSTM classifier with padding/masking
- [ ] Extract log-mel + MFCC audio features (librosa, 25 ms window / 10 ms hop), normalize with training stats, cache as `.npy`
- [ ] Run the BiLSTM on MIDI features and on audio features
- [ ] Analyze: where does each input fail? (which emotions suffer most from missing timbre: MIDI vs audio confusion matrices; accuracy vs length, vs distance from speaker's neutral; quiet emotions; speaker outliers)
- [x] Fill in reference [9] (Le & Mower Provost, ASRU 2013)
- [ ] Write report: questions, hypotheses, results, discussion

## Milestones
- **Dec 10** — report drafted
- **Dec 16** — final submission
