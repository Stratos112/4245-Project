### 2.3 Toy Data

The random numbers in the sanity check above are fine for checking the algorithm, but they don't look anything like the problem I actually care about. This section repeats the comparison against PyTorch's `ctc_loss` using data shaped like TIMIT: real phone transcriptions, real durations, variable-length utterances, and padded batches.

##### What TIMIT targets look like

Every TIMIT utterance has a `.PHN` file listing `(start_sample, end_sample, phone)` at 16 kHz. Using a 10 ms hop (160 samples) for the acoustic features, a few facts about the training utterances I have locally (704 of them) shape the toy data:

- **Long inputs, short targets.** An utterance is about 300 frames (98 to 625) for about 38 phones (10 to 71). That is roughly 8 frames per phone, so `T >= L + R` is never close to being violated.
- **Variable length.** Both `T` and `L` vary a lot between utterances, so a batch has to be padded, and the loss has to be told the real `in_lengths` and `tar_lengths`. My earlier sanity check never exercised this.
- **61 phone symbols plus blank.** That is `V = 62` with blank at index 0. It includes closures (`bcl`, `dcl`, `kcl`...) which are almost always followed by their burst (`b`, `d`, `k`...), and `h#` silence at both ends of every utterance.
- **Repeated adjacent phones are almost nonexistent.** Only 2 of the 704 utterances contain one. That means the "blank required between repeats" rule barely matters for TIMIT, but it is the one rule that can silently break an implementation, so one of the toy utterances (`SX235`, "I itemize all accounts in my agency", which has `ay ay`) is a real example, deliberately included so the batch exercises it.

The toy batch is four real utterances: a short one (98 frames), two medium ones, and a long one (480 frames).

##### Faking the model output

I don't have a trained biLSTM yet, so for now the "model output" is a single snapshot of an untrained one: random logits through a `log_softmax`, shaped `(T_max, batch, 62)`. There is no signal in it, and that's fine, because the point is only that my loss and PyTorch's agree on a batch shaped like TIMIT. The frames past the end of each utterance (padding) are junk too, and if my implementation handles lengths correctly they have no effect on the loss.
