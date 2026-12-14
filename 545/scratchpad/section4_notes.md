# Section 4 (remaining): talking points per cell

Code is in `section4_cells.py` (one `# %% [CELL n]` block per notebook code cell). Numbers come from a full run on TIMIT with SA dropped (3,696 train + 1,344 test = 5,040 utterances), 10 ms window / 5 ms hop. The 4.1 cells (manifest, dataset statistics) are already in the notebook.

Paste order: CELL 1 at the end of 4.1, CELLs 2-4 in 4.2, CELLs 5-6 in 4.3. Check with `python3 -I scratchpad/run_section4.py` from `545/` (about 3.5 minutes).

---

## End of 4.1

**Cell 1: validation split**
- The paper's "5% (184)" training utterances, chosen at random for early stopping. 184 is 5% of 3,696 (184.8)
- Random *utterances*, not speakers, so the same speaker can be in train and val (val has 155 speakers, all also in train). Fine for early stopping
- Result: train 3,512 / val 184 / test 1,344 utterances. Frames: 2.15M / 0.11M / 0.83M
- `rng` is seeded (545), so the split is reproducible
- Test is untouched: 168 speakers, none shared with train

## 4.2 MFCC Extraction

**Cell 2: extractor**
- Graves: "10ms frames, overlapped by 5ms, using 12 MFCCs from 26 filter-bank channels", plus log-energy and the first derivative of everything: 13 + 13 = 26 features per frame. That is the biLSTM's input size
- Window 160 samples, hop 80 samples, 200 frames per second
- Waveform -> mel filter bank -> log -> DCT. Keep c1-c12 (c0 is dropped; the separate log-energy takes its role)
- The paper doesn't give the FFT size. I zero-pad to 256, the next power of two above 160
- Frame `t` is centred on sample `t * 80`, so `T = n_samples // 80 + 1`. This is what ties features to labels
- The `SX235` example gives 477 frames from the audio but 476 from the labels (a few samples of audio past the last label). This sets up the trim in cell 4
- Shape is `(T, 26)`: time first, features second

**Cell 3: visual check**
- c1-c12 for `SX235`, each z-scored, with the phone boundaries on top (the log-energy column is left out)
- Silence at both ends looks flat; the fricative `s` and the vowels look clearly different
- Boundaries are gradual (coarticulation), so the boundary error can't be zero

**Cell 4: all features + normalisation**
- Trim audio to the last labelled sample. 96% of utterances have some audio past it, usually under one window (10 ms). 63 of 5,040 have more than 160 samples (2 hops), up to 1.6 s. Every frame needs a label for the CE baseline, and the assert checks it
- z-score each feature to mean 0 and standard deviation 1 using the training partition only, so val and test don't leak in. The alternative is per-utterance normalisation
- Everything lives in memory: 321 MB, about 2 minutes. Caching to disk is the next step if that gets annoying

## 4.3 Phoneme Encoding

**Cell 5: encoding**
- Three things come from one `.PHN` file: the phone *sequence* (the CTC target), a label for each *frame* (CE baseline only), and *boundaries in ms* (evaluation only)
- Blank is 0 and phones are 1-61, as in Section 2/3
- Frame labels use each frame's centre sample. Section 3 rounded durations instead; this has no cumulative rounding drift
- Train and decode on all 61 phones. Fold to 39 (Lee & Hon) only when scoring PER: closures, `pau`, `epi` and `h#` become `sil`, `q` is deleted. `fold_table` maps id61 to id39 (blank stays 0, deleted phones -1)
- Folding hides errors like `ix` vs `ih`, which are often not real errors
- Source check: the 2013 paper (Graves, Mohamed, Hinton) trains and decodes on 61, then maps to 39 for scoring (Lee & Hon). The 2008 report trains directly on the 39. The 2006 ICML paper never mentions folding and scores label error rate on its 61-phone lexicon
- `SX235`: the 61-phone target `h# ay ay dx ix m ...` folds to `sil ay ay dx ih m ...`. The repeated `ay ay` is still there, so the repeat still needs a blank between

**Cell 6: Dataset + collate**
- Pad variable lengths and carry the true lengths. This is exactly what Section 3 did, now for real
- Padded targets are ignored by CTC (it uses the lengths). Frame-label padding is `-100`, PyTorch's ignore index for cross entropy
- Features are `(B, T, 26)` for the LSTM. CTC wants `(T, B, V)`, so the model will permute
- Batches of 16, shuffled: 220 train batches. Sorting by length would reduce padding (a possible speedup, not done)

---

## Possible extension (end of notebook, if time)

Frame protocol comparison. The notebook follows the Graves et al. 2006 (ICML) wording literally: 10 ms window (WIN=160), 5 ms hop (HOP=80), 200 frames/s. The 2005 *Neural Networks* paper says a 25 ms input window with a 10 ms frame step (WIN=400, HOP=160, 100 frames/s). To compare: change WIN/HOP in the config cell and rerun. Frame counts halve, so every frame-based number changes (mean frames per utterance about 613 -> 307; tightest frames-per-phone about 9.6 -> 4.8). `N_FFT` would need to go up to 512 for a 400-sample window.
