
# %% [CELL 1] TIMIT-style toy utterances -> padded batch of targets
# Phone sequences and durations below are copied from real TIMIT .PHN files.
# TIMIT stores (start_sample, end_sample, phone) at 16 kHz; with a 10 ms hop (160 samples) each
# phone's duration is just round(samples / 160) frames, written here as  phone:frames
TOY_UTTS = {
    'SI1658': ("Where were they now?",
               "h#:14 w:3 eh:7 w:7 ih:8 dh:5 ey:9 n:5 aw:26 h#:14"),
    'SX235':  ("I itemize all accounts in my agency.",   # real example of a repeated phone: 'ay ay'
               "h#:18 ay:15 ay:13 dx:3 ix:4 m:7 ay:16 z:7 q:8 ao:10 l:4 ax:6 kcl:4 k:5 aw:12 n:5 "
               "tcl:6 t:1 s:8 ix:5 n:5 m:3 ay:12 ey:11 dcl:4 jh:4 ix:3 n:6 s:10 iy:9 h#:14"),
    'SA1':    ("She had your dark suit in greasy wash water all year.",
               "h#:60 sh:10 iy:10 hv:8 ae:13 dcl:5 d:1 y:3 er:7 dcl:6 d:2 aa:9 r:8 kcl:7 k:2 s:13 "
               "uw:15 dx:3 ih:8 ng:9 gcl:4 g:4 r:4 iy:9 s:14 iy:7 w:12 aa:12 sh:17 epi:3 w:8 aa:11 "
               "dx:4 er:11 q:8 ao:14 l:6 y:12 iy:11 axr:9 h#:17"),
    'SI831':  ("Selecting bunks by economic comparison is usually an individual problem.",
               "h#:16 s:16 ax:7 l:5 eh:11 kcl:10 t:2 iy:7 ng:8 bcl:7 b:1 ah:12 ng:5 kcl:3 k:1 s:8 "
               "bcl:7 b:1 ay:12 eh:11 kcl:5 k:3 ix:2 n:5 aa:12 m:5 ix:7 kcl:9 k:6 em:7 pcl:5 p:7 "
               "er:13 ix:7 s:13 ix:6 nx:3 ih:11 zh:11 ux:13 zh:11 uw:5 ax:6 l:6 iy:12 ih:6 n:6 q:3 "
               "ih:6 n:4 dcl:3 d:1 ix:2 v:6 ih:10 dcl:3 jh:9 uw:5 el:8 pcl:8 p:7 r:6 aa:11 bcl:5 "
               "b:2 l:3 ax:8 m:8 h#:10"),
}

# The 61 TIMIT phone symbols. Index 0 is reserved for the CTC blank, so V = 62.
TIMIT_PHONES = ("aa ae ah ao aw ax ax-h axr ay b bcl ch d dcl dh dx eh el em en eng epi er ey f g gcl "
                "hh hv ih ix iy jh k kcl l m n ng nx ow oy p pau pcl q r s sh t tcl th uh uw ux v w y z zh h#").split()
assert len(TIMIT_PHONES) == 61
vocab_list = ['<blank>'] + TIMIT_PHONES
phone2id   = {p: i for i, p in enumerate(vocab_list)}
V = len(vocab_list)


def parse_utt(spec):
    """'h#:14 w:3 ...' -> (['h#','w',...], [14, 3, ...])"""
    phones, durs = zip(*(tok.split(':') for tok in spec.split()))
    return list(phones), [int(d) for d in durs]


utt_ids = list(TOY_UTTS)
parsed  = [parse_utt(TOY_UTTS[u][1]) for u in utt_ids]

# What CTC actually consumes: a padded (B, L_max) target tensor + true lengths.
# Padding value is irrelevant to the loss (everything past tar_lengths is ignored); I use 0.
phone_ids   = [torch.tensor([phone2id[p] for p in phones]) for phones, _ in parsed]
targets     = torch.nn.utils.rnn.pad_sequence(phone_ids, batch_first=True, padding_value=0).to(device)
tar_lengths = torch.tensor([len(p) for p, _ in parsed], dtype=torch.long).to(device)
in_lengths  = torch.tensor([sum(d) for _, d in parsed], dtype=torch.long).to(device)
T_max       = int(in_lengths.max())

# Frame-level ground truth alignment (one phone id per 10 ms frame). CTC never sees this -
# it has to discover it - but we use it here to build fake model outputs, and later to score boundaries.
frame_labels = [torch.tensor([phone2id[p] for p, d in zip(*u) for _ in range(d)]) for u in parsed]

print(f"{'utt':8s} {'T (frames)':>10s} {'L (phones)':>10s} {'R (repeats)':>11s} {'L+R':>5s} {'T/L':>5s}  T >= L+R?")
for u, (phones, durs) in zip(utt_ids, parsed):
    T, L = sum(durs), len(phones)
    R = sum(a == b for a, b in zip(phones, phones[1:]))
    print(f"{u:8s} {T:10d} {L:10d} {R:11d} {L+R:5d} {T/L:5.1f}  {T >= L + R}")
print(f"\ntargets: {tuple(targets.shape)}   in_lengths: {in_lengths.tolist()}   tar_lengths: {tar_lengths.tolist()}")
print("SA1 :", TOY_UTTS['SA1'][0])
print("      ", ' '.join(vocab_list[i] for i in targets[utt_ids.index('SA1'), :12].tolist()), "...")


# %% [CELL 2] One snapshot of fake model output
# A trained biLSTM would hand us log_probs of shape (T_max, B, V). Until we have one, a single snapshot of an
# untrained model: random logits -> log_softmax. No signal at all, which is fine here; we only care that
# both implementations agree on a TIMIT-shaped batch (variable lengths, padding, V = 62).
# Frames past each utterance's true length are junk too, and CTC should ignore them.
torch.manual_seed(545)
logits    = torch.randn(T_max, len(parsed), V)
log_probs = logits.log_softmax(dim=-1).to(device)
print("log_probs:", tuple(log_probs.shape), "(T_max, batch, vocab)")


# %% [CELL 3] Mine vs. PyTorch
ctc_loss   = CTC(log_probs, targets, in_lengths, tar_lengths)
torch_loss = torch.nn.functional.ctc_loss(log_probs=log_probs, targets=targets, input_lengths=in_lengths,
                                          target_lengths=tar_lengths, blank=0, reduction="none")

print(f"{'utt':8s} {'mine':>10s} {'torch':>10s} {'|diff|':>10s}")
for i, u in enumerate(utt_ids):
    print(f"{u:8s} {ctc_loss[i].item():10.3f} {torch_loss[i].item():10.3f} {abs(ctc_loss[i] - torch_loss[i]).item():10.1e}")
print(f"MATCH: {'They match!' if torch.allclose(ctc_loss, torch_loss, rtol=1e-4, atol=1e-3) else 'They dont match...'}")
