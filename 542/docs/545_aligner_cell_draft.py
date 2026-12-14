import torchaudio
import cmudict

# CS 545 aligner: BiLSTM + CTC trained on TIMIT phones (checkpoint from my 545 project, copied into checkpoints/)
HOP545, WIN545 = 80, 160                      # 5 ms hop, 10 ms window at 16 kHz, same as 545 (200 frames per second)
TIMIT_PHONES = ("aa ae ah ao aw ax ax-h axr ay b bcl ch d dcl dh dx eh el em en eng epi er ey f g gcl "
                "hh hv ih ix iy jh k kcl l m n ng nx ow oy p pau pcl q r s sh t tcl th uh uw ux v w y z zh h#").split()
PHONE_ID = {p: i + 1 for i, p in enumerate(TIMIT_PHONES)}      # id 0 is the CTC blank

mfcc_tf = torchaudio.transforms.MFCC(sample_rate=SR, n_mfcc=13, melkwargs=dict(n_fft=256, win_length=WIN545, hop_length=HOP545, n_mels=26))

def extract_features(wav):
    """(n_samples,) -> (T, 26): c1..c12, log-energy and the first derivative of each. Identical to the 545 notebook."""
    mfcc = mfcc_tf(wav)[1:]
    frames = torch.nn.functional.pad(wav[None, None], (WIN545 // 2, WIN545 // 2), mode='reflect')[0, 0].unfold(0, WIN545, HOP545)
    log_e = frames.pow(2).sum(-1).clamp_min(1e-10).log()[None]
    base = torch.cat([mfcc, log_e])
    return torch.cat([base, torchaudio.functional.compute_deltas(base)]).T.contiguous()

class BiLSTM(torch.nn.Module):
    def __init__(self, n_in=26, n_hidden=100, n_out=len(TIMIT_PHONES) + 1):
        super().__init__()
        self.lstm = torch.nn.LSTM(n_in, n_hidden, batch_first=True, bidirectional=True)
        self.out = torch.nn.Linear(2 * n_hidden, n_out)
    def forward(self, x):
        return self.out(self.lstm(x)[0])

# the model speaks TIMIT's phone set, ESD's words come with CMU dictionary pronunciations (ARPAbet), so translate between them.
# TIMIT labels a stop as closure + release (b -> bcl b), and the model was trained that way, so the targets are built that way too.
STOPS = {'b': 'bcl b', 'd': 'dcl d', 'g': 'gcl g', 'p': 'pcl p', 't': 'tcl t', 'k': 'kcl k', 'ch': 'tcl ch', 'jh': 'dcl jh'}
REDUCED = {'ah': ('ah', 'ax'), 'er': ('er', 'axr'), 'ih': ('ih', 'ix')}      # (stressed, unstressed) TIMIT phone for the same ARPAbet vowel

def arpa_to_timit(arpa):
    phone, stress = re.match(r'([a-z]+)(\d?)', arpa.lower()).groups()
    if phone in REDUCED:
        return [REDUCED[phone][stress == '0']]
    return STOPS.get(phone, phone).split()

CMU = cmudict.dict()                          # first listed pronunciation of each word
def word_targets(words):
    """words -> one list of phone ids per word; None if the dictionary does not know one of them."""
    if any(w not in CMU for w in words):
        return None
    return [[PHONE_ID[t] for arpa in CMU[w][0] for t in arpa_to_timit(arpa)] for w in words]

def ctc_force_align(logp, target):
    """Best CTC path through the phone sequence (Viterbi over the blank-padded target). Returns the state of each frame:
    odd state 2j+1 = phone j, even states = blank. None if the audio is too short to fit the phones."""
    T, S = len(logp), 2 * len(target) + 1
    ext = np.zeros(S, int); ext[1::2] = target
    skip = np.zeros(S, bool); skip[3::2] = ext[3::2] != ext[1:-2:2]       # may jump over a blank only between two different phones
    NEG = -1e30
    score = np.full((T, S), NEG); back = np.zeros((T, S), np.int8)
    score[0, :2] = logp[0, ext[:2]]
    for t in range(1, T):
        prev = score[t - 1]
        cand = np.stack([prev, np.r_[NEG, prev[:-1]], np.where(skip, np.r_[NEG, NEG, prev[:-2]], NEG)])
        back[t] = cand.argmax(0)
        score[t] = cand.max(0) + logp[t, ext]
    s = S - 1 if score[-1, S - 1] >= score[-1, S - 2] else S - 2
    if score[-1, s] < NEG / 2:
        return None
    path = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s; s -= back[t, s]
    return path

def run_545(df, tag, force=False):
    ck = torch.load(Path('checkpoints') / 'ctc_best.pt', map_location='cpu')
    model = BiLSTM(); model.load_state_dict(ck['model']); model.eval()
    ms = lambda frame: frame * HOP545 / SR * 1000                           # frame t is centred on sample t * hop
    for spk in tqdm(todo_speakers(df, tag, '545', force), desc='545'):
        rows = []
        for r in df[df.speaker == spk].itertuples():
            words = words_of(r.text)
            targets = word_targets(words)
            path = None
            if targets is not None:
                wav = torch.from_numpy(sf.read(r.path, dtype='float32')[0])
                with torch.no_grad():
                    logp = model(((extract_features(wav) - ck['feat_mean']) / ck['feat_std'])[None])[0].log_softmax(-1).numpy()
                sil = PHONE_ID['h#']
                path = ctc_force_align(logp, [sil] + [p for w in targets for p in w] + [sil])      # h# on each side: the model was trained with silence there
            if path is None:                                                # unknown word or clip too short: keep the rows, mark them NaN
                rows += [(r.uid, i, w, np.nan, np.nan) for i, w in enumerate(words)]
                continue
            # CTC fires a short spike somewhere inside each phone and emits blank elsewhere, so the frames where a word's phones fire
            # are narrower than the word. The first/last frame where each word fires, then the word edge goes halfway to its neighbour's.
            first, last, j = {}, {}, 1
            for t, s in enumerate(path):
                if s % 2:
                    first.setdefault((s - 1) // 2, t); last[(s - 1) // 2] = t
            spans = []
            for w in targets:
                spans.append((first[j], last[j + len(w) - 1])); j += len(w)
            for i, w in enumerate(words):
                start = ms(spans[i][0] - .5) if i == 0 else (ms(spans[i - 1][1]) + ms(spans[i][0])) / 2
                end = ms(spans[i][1] + .5) if i == len(words) - 1 else (ms(spans[i][1]) + ms(spans[i + 1][0])) / 2
                rows.append((r.uid, i, w, start, end))
        save_shard(rows, tag, '545', spk)

run_545(subset, 'subset')
