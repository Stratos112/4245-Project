# Section 4 (Data): talking points per cell

Code is in `section4_cells.py`; each `# %% [CELL n]` block is one notebook code cell. Numbers below come from the real run on the full TIMIT (SA dropped: 3,696 train + 1,344 test = 5,040 utterances).

**Depends on earlier sections:** `torch`, `device`, `CTC`, `TIMIT_PHONES`, `vocab_list`, `phone2id`, `V`. The notebook's working directory must be `545/`. Cell 9 takes about 2.5 minutes on CPU. Features follow Graves et al. 2006 (10 ms window, 5 ms hop, 26 features per frame).

---

## 4.1 Load & Inspect

 

**Cell 3: manifest**
- Layout is dialect region / speaker / sentence. The three sentence types: SA (2 sentences read by *everyone*), SI (varied), SX (phonetically-compact set)
- Full TIMIT: 462 train speakers and 168 test speakers, all 8 dialect regions in both. Every label file has its audio. SA is dropped right after this (Graves et al. 2008 and 2013 say SA was discarded; the 2005 frame totals fit SA-free data)
- Utterance id = `speaker_sentence`

**Cell 4: a toy utterance as audio** (moved up to section 3)
- `SX235`, "I itemize all accounts in my agency". The boundaries come straight from the toy `phone:frames` string (frames x 5 ms), and the toy total of 2.38 s matches the real audio
- The two `ay`s are two adjacent segments, which is the repeat that needs a blank between them (Section 2)
- Phones are short (closures, flaps at 10-30 ms), words run together, `h#` silence at both ends

**Cell 5: dataset statistics**
- Frames per utterance: mean 613 (184 to 1,558) at 200 frames per second. Phones: mean 39 (10 to 75). Never fewer than 9.6 frames per phone, so `T >= L + R` always holds (Section 2.1)
- Only 18 of 5,040 utterances have an adjacent repeated phone (the `ay ay` from Section 3 is one of them)
- Phone frequencies are very skewed (`h#`, `ix`, `n`, `s`, `tcl` at the top, about 7,700 to 10,100 occurrences each; `eng` has 30, `em` 171, `zh` 222), so rare phones will be hard to learn
- Most output frames will be blank or repeats. That's the point of CTC

**Cell 6: validation split (Graves et al.)**
- The paper's "5% (184)" of the training utterances, chosen at random for early stopping: random utterances, not speakers. Dropping SA is by sentence type (a deterministic 20%); the 184 are then drawn at random from what remains
- Sizes here: train 3,512, val 184, test 1,344. 184 is 5% of 3,696
- The 2006 paper says nothing about SA; the 2008 report says "SA sentences were discarded" and the 2013 paper says "all SA records removed". 4,620 x 0.8 = 3,696, which also matches the 2005 *Neural Networks* split
- Random utterances means the same speaker can be in train and val. Fine for early stopping, worth a sentence

## 4.2 MFCC Extraction

**Cell 7: extractor**
- Graves: "10ms frames, overlapped by 5ms, using 12 MFCCs from 26 filter-bank channels", plus the log-energy and the first derivatives of everything: 13 + 13 = 26 features per frame. This is the biLSTM's input size
- Window = 10 ms = 160 samples, hop = 5 ms = 80 samples, so frames overlap by 5 ms and there are 200 per second
- Waveform to mel filter-bank to log to DCT; keep c1-c12 (c0 is dropped, the separate log-energy takes its role)
- The paper doesn't give the FFT size; I zero-pad to 256 (next power of two above 160)
- Frame `t` is centred on sample `t * 80`, so `T = n_samples // 80 + 1`. This ties features to labels
- The cell's `SX235` example gives 477 frames from the audio but 476 from the labels (a few samples of audio past the last label). Sets up the trim in cell 9

**Cell 8: visual check**
- Plots c1-c12 (the log-energy column is left out)
- Silence at both ends looks flat; fricatives (`s`) and vowels look clearly different
- Boundaries are gradual (coarticulation), so the boundary error won't be zero

**Cell 9: all features + normalisation**
- Trim audio to the last labelled sample. 96% of utterances have some audio past it, but usually under one window (10 ms). 63 of 5,040 have more than 160 samples (2 hops), up to 1.6 s. Every frame needs a label for the CE baseline
- z-score each feature to mean 0 and standard deviation 1 over the training set, as in the paper (train partition only, so validation and test don't leak in) The alternative is per-utterance normalisation
- Everything lives in memory (321 MB, about 2 minutes). Caching to disk is the next step if that gets annoying

## 4.3 Phoneme Encoding

**Cell 10: encoding**
- Three things come from one `.PHN` file: the phone *sequence* (the CTC target), a label for each *frame* (CE baseline only), and *boundaries in ms* (evaluation only)
- Blank is 0 and phones are 1-61, as in Section 3
- Frame labels come from each frame's centre sample. Section 3 rounded durations instead. This is cleaner, with no cumulative rounding drift
- Train and decode on all 61 phones. Fold to 39 (Lee & Hon) only when scoring PER: closures, `pau`, `epi` and `h#` become `sil`, `q` is deleted. `fold_table` maps id61 to id39
- Folding hides errors like `ix` vs `ih`, which are often not real errors

**Cell 11: Dataset + collate**
- Pad variable lengths and carry the true lengths. Exactly what Section 3 did, now for real
- Padded targets are ignored by CTC. Frame-label padding is `-100`, PyTorch's ignore index for cross entropy
- Features are `(B, T, 26)` for the LSTM. CTC wants `(T, B, V)`, so the model will permute
- Batches of 16, shuffled. Sorting by length would reduce padding (a possible speedup, not done)

**Cell 12: smoke test**
- A real batch with fake `log_probs` through your `CTC` matches PyTorch. This closes the loop with Section 2
- Section 5 replaces `fake_log_probs` with the biLSTM's output
- Mean loss of about 2,320 per utterance (long sequences at a 5 ms hop) is what an untrained model looks like. Training should bring it down
