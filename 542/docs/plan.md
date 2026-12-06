# CS 542 — Plan

## Strategy
Convert prosodic features (pitch → MIDI note, duration → note length, energy → velocity) into MIDI token sequences, then classify emotion from those sequences. The key framing: same transcript spoken in different emotions produces different "music" — the MIDI representation makes that learnable.

**Unit of measurement: one word = one note.** Pitch = median F0 over the word, duration = word duration, velocity = RMS energy. ESD utterances average ~6 words / ~2.7 s, so sequences are short (~6 notes). Phones, syllables and vowel nuclei were considered and deferred (phones need MFA, unvoiced phones have no F0, and per-phone duration needs normalization). Raw 10 ms frames are not notes; they are the substrate for the continuous-feature control.

**Word boundaries: ESD does NOT provide word-level timestamps** (each speaker folder has only `00XX.txt` with `id<TAB>text<TAB>emotion`, plus wavs). Forced alignment is therefore required, and the 545 aligner is no longer optional. Compare three aligners on the same utterances:
1. **WhisperX** (uses wav2vec2 for alignment)
2. **Montreal Forced Aligner (MFA)**
3. **545 aligner** (BiLSTM + CTC)

Pick the winner with a graph comparing the three (e.g. boundary agreement / duration distributions) plus ~5 listened-to samples of each. The final choice may be partly subjective; say so in the write-up.

Classifier tiers:
1. **Baseline** — logistic regression on utterance-level summary stats (mean pitch, range, speaking rate)
2. **Main** — BiLSTM over the MIDI note sequences (padding/masking)

Also run both classifiers on raw continuous pitch/energy (frame-level) to measure what MIDI quantization costs. The raw-audio control is the same BiLSTM on continuous features.

Dropped: HMM-per-emotion classifier, and any other models/layers discussed earlier.

Dataset: ESD, English speakers 0011–0020. Same sentences per speaker per emotion → text can't leak the answer. **Keep all 5 emotions** (Angry, Happy, Neutral, Sad, Surprise); no merging (chance = 20%). Test on held-out speakers to guard against the speaker-identity shortcut.

Research question 3 is measured two ways: accuracy against utterance length, and accuracy against distance from a speaker's neutral prosody.

## TODO
- [ ] Request IEMOCAP license from USC (if using IEMOCAP as supplement)
- [x] Download and explore ESD; confirm timestamp format and emotion labels (no word timestamps; 5 emotions)
- [ ] Run WhisperX, MFA and the 545 aligner on ESD; compare (graph + ~5 samples each); pick one
- [ ] Build prosody extraction pipeline: pitch (YIN or pYIN), energy, duration per word
- [ ] Build MIDI conversion: pitch → nearest semitone, duration → grid quantization, energy → velocity
- [ ] Implement baseline (logistic regression on summary stats)
- [ ] Implement BiLSTM classifier with padding/masking
- [ ] Run both classifiers on MIDI features and on raw continuous features
- [ ] Analyze: where does each model fail? (accuracy vs length, vs distance from speaker's neutral; quiet emotions; speaker outliers)
- [x] Fill in reference [9] (Le & Mower Provost, ASRU 2013)
- [ ] Write report: questions, hypotheses, results, discussion

## Milestones
- **Nov 15** — ESD loaded, prosody pipeline + MIDI conversion working
- **Nov 26** — classifiers trained and scored
- **Dec 10** — report drafted
- **Dec 16** — final submission
