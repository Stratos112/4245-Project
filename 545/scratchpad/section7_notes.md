# Section 7 notes (talking points, not prose for the notebook)

## 7.1 Viterbi forced alignment
- **The question it answers:** training only ever told the network *which* phones were said, never *when*. Forced alignment asks the trained
  network: given that these phones were said, in this order, which frame-by-frame path through the lattice is most probable?
- **It is the section 2 lattice again**, but with `max` where the loss had a sum. The loss adds up the probability of every valid path;
  Viterbi keeps only the best one at each state and remembers where it came from (the `back` array), then walks backwards from the end.
- **Same transition rules as the CTC loss:** stay, step to the next state, or skip a blank to the next phone (not if the phone repeats).
  A path starts on the first blank or the first phone and ends on the last blank or the last phone. A phone state can never be skipped,
  so every phone gets at least one frame.
- **CE alignment** is the baseline's version: no blanks, every frame belongs to some phone, each phone gets at least one frame,
  phones come in order. Same dynamic program, two moves (stay / advance) instead of three.
- **Checks (cell 2):** (1) collapsing the path (merge repeats, drop blanks) gives back exactly the target phones; (2) the best path's log
  probability is at most `-ctc_loss`, since one path is part of the sum over all paths (e.g. -62.3 vs -47.3 on one utterance);
  (3) CE paths visit every phone once, in order.
- **Boundary convention** (the one decision to make, needed for 8.2): a boundary is "the first frame a phone's state is on the path",
  converted to ms with frame t centred on sample t * HOP, the same convention as `encode()`. Phone 0 (h#) is skipped when scoring,
  since TIMIT starts it at 0 by definition.

## 7.2 What the picture shows
- Top: waveform with TIMIT's hand-labelled phone starts (grey lines).
- Middle (CTC): the probability of each target phone at each frame, with a bottom row for blank. The network is almost always saying
  "blank" (dark bottom row) and fires each phone in a one- or two-frame **spike**. The Viterbi path (orange) just connects the spikes.
- Bottom (CE): each phone gets a wide block, because the baseline was trained to label every frame. The path steps through them.
- This is the visual version of the control-group point: CTC finds *that* a phone happened and roughly where; it does not
  claim the phone spans the whole interval. That matters for boundary error (below).

## Experiment, validation set, 6,859 boundaries (a guide for the 8.2 decision, not final numbers: 8.2 should use the test set)
| convention                                   | mean   | median  | within 20 ms |
|----------------------------------------------|--------|---------|--------------|
| CTC, first frame the phone is on the path    | 35.0   | 20.5 ms | 49.7 %       |
| CTC, midpoint of the blank gap before it     | 25.5   | 19.1 ms | 53.0 %       |
| CE, first frame the phone is on the path     | 10.1   | 5.3 ms  | 88.6 %       |
- CE is better at boundaries, and it is expected to be: it was trained on exactly these hand labels frame by frame.
- CTC's spike lands somewhere inside the phone, not at its start, so "first frame" is a poor boundary definition for it. Taking the
  midpoint of the blank gap between two spikes helps (mean 35.0 to 25.5 ms) but doesn't close the gap. This is a convention choice,
  not a bug: the checks in cell 2 show the paths themselves are right.
- If you want to keep one convention for both models for fairness, "first frame" is the simple one; if you want to show CTC fairly,
  report both and say why. Your call; I have only put the first-frame version in the cells.
- "Within 20 ms" is the standard TIMIT boundary tolerance, if you want a second number next to the mean.
