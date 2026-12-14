#!/usr/bin/env python3
"""Hand-label word start/end times for a sample of ESD utterances (point and click, in the browser).

    python label_boundaries.py                  # then open http://localhost:8765
    python label_boundaries.py --per-emotion 10 # a bigger sample (only matters the first time, see below)

Needs data/alignments/subset.csv (written by the notebook's 3.1 cell). No extra packages beyond the notebook's own.

How it works
  - The sample is drawn once from the comparison subset (n per emotion, seeded, shuffled so you don't label all of one
    emotion in a row) and frozen in data/alignments/manual_sample.csv. Delete that file to draw a new one.
  - You see the waveform and hear the audio. Each aligner's output is deliberately NOT shown, so your labels aren't
    anchored to any of them.
  - Every save writes data/alignments/manual_raw/<uid>.json and rebuilds data/alignments/subset/manual/<speaker>.csv in
    the same format the aligners use (uid, word_idx, word, start_ms, end_ms), so 'manual' can be loaded like an aligner.

Labeling convention (write the one you actually used in the notebook): start = where the word's first sound begins,
end = where its last sound ends. Pauses between words are left unlabeled.
"""
import argparse
import json
import math
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
COLS = ['uid', 'word_idx', 'word', 'start_ms', 'end_ms']
UID_RE = re.compile(r'^\d{4}_\d{6}$')


def words_of(text):                  # identical to the notebook's, so word indices line up with the aligners'
    return re.findall(r"[a-z']+", text.lower())


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(data) if isinstance(data, str) else tmp.write_bytes(data)
    tmp.replace(path)


class Store:
    def __init__(self, root, align_dir, per_emotion, seed):
        self.root, self.align, self.lock = root, align_dir, threading.Lock()
        self.raw_dir = align_dir / 'manual_raw'
        subset_csv, sample_csv = align_dir / 'subset.csv', align_dir / 'manual_sample.csv'
        if not sample_csv.exists():
            if not subset_csv.exists():
                sys.exit(f'{subset_csv} not found: run the notebook through cell 3.1 first')
            sub = pd.read_csv(subset_csv, dtype={'speaker': str})
            sample = (sub.groupby('emotion', group_keys=False).sample(n=per_emotion, random_state=seed)
                         .sample(frac=1, random_state=seed))                    # shuffle the labeling order
            write_atomic(sample_csv, sample[['uid', 'speaker', 'emotion', 'text']].to_csv(index=False))
            print(f'drew a new sample of {len(sample)} utterances -> {sample_csv}')
        sample = pd.read_csv(sample_csv, dtype={'speaker': str})
        self.rows = {}
        self.order = []
        for r in sample.itertuples():
            path = root / r.speaker / r.emotion / f'{r.uid}.wav'
            self.rows[r.uid] = dict(uid=r.uid, speaker=r.speaker, emotion=r.emotion, text=r.text,
                                    words=words_of(r.text), path=path, dur_ms=sf.info(path).duration * 1000)
            self.order.append(r.uid)

    def label(self, uid):
        p = self.raw_dir / f'{uid}.json'
        return json.loads(p.read_text()) if p.exists() else None

    def items(self):
        out = []
        for uid in self.order:
            r, lab = self.rows[uid], self.label(uid)
            out.append(dict(uid=uid, speaker=r['speaker'], emotion=r['emotion'], text=r['text'], words=r['words'],
                            dur_ms=r['dur_ms'], label=lab, status='todo' if lab is None else 'skipped' if lab['skip'] else 'done'))
        return out

    def validate(self, uid, body):
        r = self.rows[uid]
        skip, note = bool(body.get('skip')), str(body.get('note', ''))[:500]
        if skip:
            return dict(uid=uid, skip=True, note=note, words=[], saved_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
        w = body.get('words')
        if not isinstance(w, list) or len(w) != len(r['words']):
            raise ValueError(f'expected {len(r["words"])} words, got {len(w) if isinstance(w, list) else "none"}')
        out, prev_end = [], 0.0
        for i, (word, x) in enumerate(zip(r['words'], w)):
            s, e = x.get('start_ms'), x.get('end_ms')
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (s, e)):
                raise ValueError(f'word {i} ({word}): missing start or end')
            if not (0 <= s < e <= r['dur_ms'] + 1):
                raise ValueError(f'word {i} ({word}): need 0 <= start < end <= {r["dur_ms"]:.0f} ms')
            if s < prev_end:
                raise ValueError(f'word {i} ({word}): starts before the previous word ends')
            prev_end = e
            out.append(dict(word=word, start_ms=round(s, 1), end_ms=round(e, 1)))
        return dict(uid=uid, skip=False, note=note, words=out, saved_at=time.strftime('%Y-%m-%dT%H:%M:%S'))

    def save(self, uid, body):
        lab = self.validate(uid, body)
        with self.lock:
            write_atomic(self.raw_dir / f'{uid}.json', json.dumps(lab, indent=1))
            self.rebuild_shard(self.rows[uid]['speaker'])
        return lab

    def rebuild_shard(self, speaker):
        rows = []
        for p in sorted(self.raw_dir.glob(f'{speaker}_*.json')):
            lab = json.loads(p.read_text())
            if not lab['skip']:
                rows += [(lab['uid'], i, w['word'], w['start_ms'], w['end_ms']) for i, w in enumerate(lab['words'])]
        write_atomic(self.align / 'subset' / 'manual' / f'{speaker}.csv', pd.DataFrame(rows, columns=COLS).to_csv(index=False))


def make_handler(store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):       # keep the terminal quiet
            pass

        def reply(self, code, body, ctype='text/plain; charset=utf-8'):
            body = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def uid_of(self, prefix):
            uid = unquote(self.path[len(prefix):].split('?')[0])
            return uid if UID_RE.match(uid) and uid in store.rows else None   # only the sampled files can ever be served

        def do_GET(self):
            if self.path.split('?')[0] == '/':
                self.reply(200, PAGE, 'text/html; charset=utf-8')
            elif self.path.startswith('/api/items'):
                self.reply(200, json.dumps(store.items()), 'application/json')
            elif self.path.startswith('/audio/'):
                uid = self.uid_of('/audio/')
                if uid is None:
                    return self.reply(404, 'no such utterance')
                self.reply(200, store.rows[uid]['path'].read_bytes(), 'audio/wav')
            else:
                self.reply(404, 'not found')

        def do_POST(self):
            if not self.path.startswith('/api/label/'):
                return self.reply(404, 'not found')
            uid = self.uid_of('/api/label/')
            n = int(self.headers.get('Content-Length', 0))
            if uid is None or n > 1_000_000:
                return self.reply(400, 'bad request')
            try:
                lab = store.save(uid, json.loads(self.rfile.read(n)))
            except (ValueError, json.JSONDecodeError, AttributeError) as e:
                return self.reply(400, str(e))
            self.reply(200, json.dumps(lab), 'application/json')
    return H


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Label word boundaries</title>
<style>
 *{box-sizing:border-box} body{margin:0;font:14px system-ui,sans-serif;color:#222;display:grid;grid-template-columns:230px 1fr;height:100vh}
 #side{border-right:1px solid #ddd;overflow:auto;background:#fafafa} #side h3{margin:10px 12px 4px;font-size:13px}
 .it{padding:6px 12px;cursor:pointer;display:flex;gap:8px;border-bottom:1px solid #eee} .it:hover{background:#eef} .it.cur{background:#dde8ff}
 .it .s{width:14px} .done .s{color:#2a9d4a} .skipped .s{color:#999}
 #main{padding:12px 18px;overflow:auto} #text{font-size:18px;margin:2px 0 8px} #meta{color:#666;margin-bottom:6px}
 #wrap{position:relative} canvas{width:100%;height:240px;display:block;border:1px solid #ccc;background:#fff;cursor:crosshair}
 #bar{display:flex;gap:8px;align-items:center;margin:8px 0;flex-wrap:wrap} button{font:inherit;padding:4px 10px;cursor:pointer}
 #msg{min-height:20px;color:#a33} #status{font-weight:600;margin:6px 0}
 #chips{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0} .chip{border:1px solid #ccc;border-radius:6px;padding:5px 8px;background:#fff}
 .chip.active{border-color:#36c;box-shadow:0 0 0 2px #cdf} .chip b{display:block;margin-bottom:3px}
 .chip button{padding:1px 6px;font-size:12px;margin-right:3px} .m.tgt{outline:2px solid #36c}
 .m.s.set{background:#d8f1df} .m.e.set{background:#f6d9d6} #range{width:100%} .help{color:#666;font-size:12.5px;line-height:1.5;margin-top:10px}
 #readout{position:absolute;right:6px;top:4px;font:12px monospace;color:#666;background:#fffc;padding:1px 4px}
</style></head><body>
<div id="side"><h3 id="prog"></h3><div id="list"></div></div>
<div id="main">
 <div id="meta"></div><div id="text"></div>
 <div id="wrap"><canvas id="wave"></canvas><div id="readout"></div></div>
 <input id="range" type="range" min="0" max="1000" value="0">
 <div id="bar">
  <button id="pAll">▶ all</button><button id="pView">▶ view</button><button id="stop">■ stop</button>
  <label>speed <select id="rate"><option value="1">1×</option><option value="0.75">0.75×</option><option value="0.5">0.5×</option><option value="0.4">0.4×</option><option value="0.3">0.3×</option><option value="0.25">0.25×</option><option value="0.2">0.2×</option><option value="0.15">0.15×</option><option value="0.1">0.1×</option></select></label>
  <label title="how much audio you hear before a word's start (▶ on a chip) or before the point you right-click. 0 starts exactly there.">drop-in <input type="number" id="preroll" min="0" max="2000" step="10" value="80" style="width:64px"> ms</label>
  <label title="how much audio keeps playing after a word's end (▶ on a chip). 0 stops exactly at the end marker.">follow-through <input type="number" id="postroll" min="0" max="2000" step="10" value="80" style="width:64px"> ms</label>
  <label><input type="checkbox" id="clicks"> clicks at markers</label>
  <button id="zin">+</button><button id="zout">−</button><button id="zfit">fit</button>
  <button id="undo">↶ undo</button><button id="clear">clear all</button>
 </div>
 <div id="status"></div><div id="msg"></div><div id="chips"></div>
 <div id="bar2" style="display:flex;gap:10px;align-items:center;margin-top:6px">
  <label><input type="checkbox" id="skip"> skip (can't label this one)</label>
  <input id="note" placeholder="note (optional)" size="40"><button id="save"><b>Save &amp; next ⏎</b></button><span id="saved"></span>
 </div>
 <div class="help"><b>Click</b> the waveform to place the next marker, in order: start of word 1, end of word 1, start of word 2, … &nbsp;
  <b>Drag</b> a marker to adjust it. &nbsp; <b>Wheel</b> zooms, <b>shift+wheel</b> pans. &nbsp; <b>Right-click</b> plays from that point (minus the drop-in). &nbsp;
  Click a chip's <i>start</i>/<i>end</i> button to redo that marker; ▶ on a chip plays that word. &nbsp;
  <b>Delete</b> clears the marker under the mouse (✕ / clear word on a chip too). &nbsp; <b>Space</b> play/stop · <b>Enter</b> save &amp; next · <b>Backspace</b> undo · <b>M</b> moves the selection to the next marker in order. &nbsp; <b>Esc</b> (or a click on blank page) ends a redo.<br>
  Convention: start = where the word's first sound begins; end = where its last sound ends. Leave pauses between words.</div>
</div>
<script>
const $ = s => document.querySelector(s);
const S = {items: [], idx: -1, buf: null, peak: 1, dur: 0, markers: [], target: null, undo: [], view: {t0: 0, t1: 1}, drag: null, hoverT: null, pos: null};
let ctx = null, playing = null, loadToken = 0;
const postroll = () => Math.max(0, (+$('#postroll').value || 0) / 1000);
const preroll = () => Math.max(0, (+$('#preroll').value || 0) / 1000);
const cur = () => S.items[S.idx];
const msg = t => { $('#msg').textContent = t || ''; };
async function api(path, opts) { const r = await fetch(path, opts); if (!r.ok) throw new Error(await r.text()); return r; }

// ---------- loading ----------
async function init() {
  S.items = await (await api('/api/items')).json();
  renderList();
  const first = S.items.findIndex(i => i.status === 'todo');
  openItem(first >= 0 ? first : 0);
}
async function openItem(i) {
  stopPlay(); const token = ++loadToken; S.idx = i; S.buf = null; msg('loading audio…'); renderList(); draw();
  ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
  const it = cur();
  const buf = await ctx.decodeAudioData(await (await api('/audio/' + it.uid)).arrayBuffer());
  if (token !== loadToken) return;
  S.buf = buf; S.dur = buf.duration; S.view = {t0: 0, t1: S.dur};
  const ch = buf.getChannelData(0); let p = 0; for (let k = 0; k < ch.length; k++) { const a = Math.abs(ch[k]); if (a > p) p = a; } S.peak = p || 1;
  const n = it.words.length, draft = localStorage.getItem('draft:' + it.uid);
  let m = draft ? JSON.parse(draft) : (it.label && !it.label.skip && it.label.words.length ? it.label.words.flatMap(w => [w.start_ms / 1000, w.end_ms / 1000]) : null);
  S.markers = (m && m.length === 2 * n) ? m : Array(2 * n).fill(null);
  S.undo = []; S.target = null; S.pos = null;
  $('#skip').checked = !!(it.label && it.label.skip); $('#note').value = (it.label && it.label.note) || ''; $('#saved').textContent = it.label ? 'saved ' + it.label.saved_at : '';
  msg(''); renderAll();
}
function renderList() {
  const done = S.items.filter(i => i.status !== 'todo').length;
  $('#prog').textContent = `${done} / ${S.items.length} labeled`;
  $('#list').innerHTML = '';
  S.items.forEach((it, i) => {
    const d = document.createElement('div'); d.className = 'it ' + it.status + (i === S.idx ? ' cur' : '');
    d.innerHTML = '<span class="s"></span><span></span>';
    d.children[0].textContent = it.status === 'done' ? '✓' : it.status === 'skipped' ? '⊘' : '·';
    d.children[1].textContent = `${it.uid}`; d.onclick = () => openItem(i); $('#list').appendChild(d);
  });
}
function renderAll() { const it = cur(); $('#meta').textContent = `${it.uid} · speaker ${it.speaker} · ${it.emotion} · ${it.dur_ms.toFixed(0)} ms · ${it.words.length} words`;
  $('#text').textContent = it.text; renderChips(); updateStatus(); updateRange(); draw(); }

// ---------- markers ----------
const nextK = () => S.target !== null ? S.target : S.markers.indexOf(null);
// Allowed range for marker k, as [min, max]. A word's own start and end must stay 1 ms apart; a word's end and the
// next word's start may sit on the same ms (the server accepts start == previous end).
function bounds(k) { let min = 0, max = S.dur;
  const gap = j => (j >> 1) === (k >> 1) ? 0.001 : 0;
  for (let j = k - 1; j >= 0; j--) if (S.markers[j] !== null) { min = S.markers[j] + gap(j); break; }
  for (let j = k + 1; j < S.markers.length; j++) if (S.markers[j] !== null) { max = S.markers[j] - gap(j); break; }
  return [min, max]; }
function changed() { localStorage.setItem('draft:' + cur().uid, JSON.stringify(S.markers)); renderChips(); updateStatus(); draw(); }
function placeAt(t) {
  const k = nextK(); if (k < 0) { msg('All markers are set. Drag one to adjust, or click a chip button to redo one.'); return; }
  const [min, max] = bounds(k), lo = min, hi = max;
  if (min > max) { msg('No room for that marker between its neighbours: move or clear one of them first.'); return; }
  let warn = '';
  if (t < min) { if (min > 0) warn = 'That is before the previous marker: dropped it as close as allowed.'; t = min; }
  else if (t > max) { if (max < S.dur) warn = 'That is after the next marker: dropped it as close as allowed.'; t = max; }
  S.undo.push([[k, S.markers[k]]]); S.markers[k] = t; changed(); msg(warn);      // a chosen start/end button stays selected, so you can keep re-clicking to adjust
}
function undo() { const u = S.undo.pop(); if (!u) return; u.forEach(([k, v]) => { S.markers[k] = v; }); S.target = null; changed(); }
function clearMarkers(ks) {                                      // clear one marker, or both of a word's; undoable as one step
  const set = ks.filter(k => S.markers[k] !== null); if (!set.length) return;
  S.undo.push(set.map(k => [k, S.markers[k]])); set.forEach(k => { S.markers[k] = null; });
  if (S.target !== null && ks.includes(S.target)) S.target = null; msg(''); changed();
}
function updateStatus() {
  const it = cur(), k = nextK();
  $('#status').textContent = k < 0 ? `All ${S.markers.length} markers set. Press Enter to save.`
    : `${S.target !== null ? 'Redo' : 'Next'}: ${k % 2 ? 'END' : 'START'} of word ${(k >> 1) + 1}/${it.words.length}  “${it.words[k >> 1]}”`;
}
function renderChips() {
  const it = cur(), k = nextK(); $('#chips').innerHTML = '';
  it.words.forEach((w, i) => {
    const d = document.createElement('div'); d.className = 'chip' + ((k >> 1) === i && k >= 0 ? ' active' : '');
    const b = document.createElement('b'); b.textContent = `${i + 1}. ${w}`; d.appendChild(b);
    [['start', 2 * i, 's'], ['end', 2 * i + 1, 'e']].forEach(([name, kk, cls]) => {
      const m = S.markers[kk], x = document.createElement('button');
      x.className = `m ${cls}` + (m !== null ? ' set' : '') + (S.target === kk ? ' tgt' : '');
      x.textContent = m === null ? name : `${name} ${(m * 1000).toFixed(0)}`;
      x.onclick = () => { S.target = (S.target === kk ? null : kk); renderChips(); updateStatus(); };
      d.appendChild(x);
      if (m !== null) { const c = document.createElement('button'); c.textContent = '✕'; c.title = `clear this ${name} marker`; c.onclick = () => clearMarkers([kk]); d.appendChild(c); }
    });
    const p = document.createElement('button'); p.textContent = '▶'; p.title = 'play this word';
    p.onclick = () => { const a = S.markers[2 * i], e = S.markers[2 * i + 1]; if (a !== null && e !== null) playRange(Math.max(0, a - preroll()), Math.min(S.dur, e + postroll())); };
    d.appendChild(p);
    const cw = document.createElement('button'); cw.textContent = 'clear word'; cw.title = 'clear both markers of this word'; cw.onclick = () => clearMarkers([2 * i, 2 * i + 1]); d.appendChild(cw);
    $('#chips').appendChild(d);
  });
}

// ---------- drawing ----------
function draw() {
  const c = $('#wave'), g = c.getContext('2d'), dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  if (!S.buf) return;
  const {t0, t1} = S.view, span = t1 - t0, x2t = x => t0 + x / W * span, t2x = t => (t - t0) / span * W;
  const top = 22, ax = 18, h = H - top - ax, mid = top + h / 2, it = cur();
  g.font = '12px system-ui'; g.textBaseline = 'top';
  it.words.forEach((w, i) => {                                   // shaded word spans + labels
    const a = S.markers[2 * i], e = S.markers[2 * i + 1];
    if (a !== null && e !== null) { g.fillStyle = i % 2 ? 'rgba(80,140,255,.10)' : 'rgba(255,170,60,.13)'; g.fillRect(t2x(a), top, t2x(e) - t2x(a), h);
      g.fillStyle = '#333'; g.textAlign = 'center'; g.fillText(w, Math.min(Math.max((t2x(a) + t2x(e)) / 2, 20), W - 20), 4); }
  });
  const ch = S.buf.getChannelData(0), sr = S.buf.sampleRate, amp = h / 2 * 0.95 / S.peak;
  g.strokeStyle = '#456'; g.fillStyle = '#456'; g.lineWidth = 1; g.beginPath();
  if (span * sr < W) {                                           // zoomed past one sample per pixel: draw the samples themselves
    for (let i = Math.max(0, Math.floor(t0 * sr) - 1); i < Math.min(ch.length, Math.ceil(t1 * sr) + 1); i++) { const x = t2x(i / sr), y = mid - ch[i] * amp; i === Math.floor(t0 * sr) - 1 || i === 0 ? g.moveTo(x, y) : g.lineTo(x, y); }
    g.stroke();
  } else {
    for (let x = 0; x < W; x++) {
      const i0 = Math.max(0, Math.floor(x2t(x) * sr)), i1 = Math.min(ch.length, Math.max(i0 + 1, Math.ceil(x2t(x + 1) * sr)));
      let lo = 1, hi = -1; for (let i = i0; i < i1; i++) { const v = ch[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
      if (hi >= lo) g.fillRect(x, mid - hi * amp, 1, Math.max(1, (hi - lo) * amp));
    }
  }
  g.strokeStyle = '#ccc'; g.beginPath(); g.moveTo(0, mid); g.lineTo(W, mid); g.stroke();
  const steps = [.001, .002, .005, .01, .02, .05, .1, .2, .5, 1, 2], step = steps.find(s => s / span * W >= 70) || 2;   // time axis
  g.fillStyle = '#666'; g.strokeStyle = '#ddd'; g.textAlign = 'left';
  for (let t = Math.ceil(t0 / step) * step; t < t1; t += step) { const x = t2x(t); g.beginPath(); g.moveTo(x, top); g.lineTo(x, H - ax); g.stroke(); g.fillText(t.toFixed(3).replace(/0+$/, '').replace(/\.$/, '') + ' s', x + 2, H - ax + 3); }
  S.markers.forEach((m, k) => {                                  // markers
    if (m === null || m < t0 || m > t1) return; const x = t2x(m), isS = k % 2 === 0;
    g.strokeStyle = isS ? '#1f9d46' : '#d1493f'; g.lineWidth = (S.drag && S.drag.k === k) || S.target === k ? 3 : 2; g.beginPath(); g.moveTo(x, top); g.lineTo(x, H - ax); g.stroke();
    g.fillStyle = g.strokeStyle; g.textAlign = isS ? 'left' : 'right'; g.fillText((isS ? '▶' : '◀') + ((k >> 1) + 1), x + (isS ? 3 : -3), top + 2);
  });
  g.lineWidth = 1;
  if (S.hoverT !== null) { g.strokeStyle = '#0003'; const x = t2x(S.hoverT); g.beginPath(); g.moveTo(x, top); g.lineTo(x, H - ax); g.stroke(); }
  if (S.pos !== null) { g.strokeStyle = '#2060ff'; g.lineWidth = 2; const x = t2x(S.pos); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H - ax); g.stroke(); }
}
function updateRange() { const span = S.view.t1 - S.view.t0, r = $('#range'); r.disabled = span >= S.dur - 1e-6; r.value = S.dur - span > 0 ? 1000 * S.view.t0 / (S.dur - span) : 0; }
function setView(t0, t1) { const min = 0.02; let span = Math.min(S.dur, Math.max(min, t1 - t0)); t0 = Math.min(Math.max(0, t0), S.dur - span); S.view = {t0, t1: t0 + span}; updateRange(); draw(); }

// ---------- mouse ----------
const mx = e => e.clientX - $('#wave').getBoundingClientRect().left;
const xToT = x => S.view.t0 + x / $('#wave').clientWidth * (S.view.t1 - S.view.t0);
function hit(x) { const W = $('#wave').clientWidth, span = S.view.t1 - S.view.t0; let best = null, bd = 7;
  S.markers.forEach((m, k) => { if (m === null) return; const d = Math.abs((m - S.view.t0) / span * W - x); if (d < bd) { bd = d; best = k; } }); return best; }
const wave = $('#wave');
wave.addEventListener('mousedown', e => { if (e.button !== 0 || !S.buf) return; const x = mx(e), k = hit(x); S.drag = {k, x0: x, moved: false, prev: k === null ? null : S.markers[k]}; });
window.addEventListener('mousemove', e => {
  if (!S.buf) return; const x = mx(e); const inside = x >= 0 && x <= wave.clientWidth;
  S.hoverT = inside ? xToT(x) : null; $('#readout').textContent = S.hoverT === null ? '' : (S.hoverT * 1000).toFixed(0) + ' ms';
  if (S.drag && S.drag.k !== null && Math.abs(x - S.drag.x0) > 3) {
    S.drag.moved = true; const [lo, hi] = bounds(S.drag.k); S.markers[S.drag.k] = Math.min(Math.max(xToT(x), lo), hi); renderChips(); }
  draw(); });
window.addEventListener('mouseup', e => {
  const d = S.drag; S.drag = null; if (!d || !S.buf) return;
  if (d.k !== null && d.moved) { S.undo.push([[d.k, d.prev]]); changed(); }
  else if (d.k === null && !d.moved && e.button === 0) placeAt(xToT(mx(e)));
  else draw(); });
wave.addEventListener('contextmenu', e => { e.preventDefault(); if (S.buf) playRange(Math.max(0, xToT(mx(e)) - preroll()), S.view.t1); });
wave.addEventListener('wheel', e => { e.preventDefault(); if (!S.buf) return; const span = S.view.t1 - S.view.t0;
  if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) { const d = (e.deltaX || e.deltaY) / wave.clientWidth * span; setView(S.view.t0 + d, S.view.t1 + d); }
  else { const t = xToT(mx(e)), f = Math.exp(e.deltaY * 0.0015), ns = Math.min(S.dur, Math.max(0.02, span * f)), r = (t - S.view.t0) / span; setView(t - r * ns, t - r * ns + ns); } }, {passive: false});
$('#range').oninput = e => { const span = S.view.t1 - S.view.t0; setView(e.target.value / 1000 * (S.dur - span), e.target.value / 1000 * (S.dur - span) + span); };
$('#zin').onclick = () => { const c = (S.view.t0 + S.view.t1) / 2, s = (S.view.t1 - S.view.t0) / 2; setView(c - s / 2, c + s / 2); };
$('#zout').onclick = () => { const c = (S.view.t0 + S.view.t1) / 2, s = (S.view.t1 - S.view.t0); setView(c - s, c + s); };
$('#zfit').onclick = () => setView(0, S.dur);
window.addEventListener('resize', draw);

// ---------- audio ----------
function stopPlay() { if (playing) { try { playing.src.stop(); } catch (e) {} cancelAnimationFrame(playing.raf); playing = null; } S.pos = null; draw(); }
function playRange(a, b) {
  if (!S.buf) return; stopPlay(); ctx.resume();
  const rate = +$('#rate').value, src = ctx.createBufferSource(), when = ctx.currentTime + 0.06;
  src.buffer = S.buf; src.playbackRate.value = rate; src.connect(ctx.destination); src.start(when, a, b - a);
  if ($('#clicks').checked) S.markers.forEach((m, k) => {
    if (m === null || m < a || m > b) return; const o = ctx.createOscillator(), g = ctx.createGain(), t = when + (m - a) / rate;
    o.frequency.value = k % 2 ? 900 : 1800; g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.35, t + 0.002); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.03);
    o.connect(g).connect(ctx.destination); o.start(t); o.stop(t + 0.04); });
  const me = {src, raf: 0}; playing = me; src.onended = () => { if (playing === me) stopPlay(); };
  const tick = () => { if (playing !== me) return; S.pos = a + Math.max(0, ctx.currentTime - when) * rate; draw(); me.raf = requestAnimationFrame(tick); }; tick();
}
$('#preroll').value = localStorage.getItem('preroll') ?? 80; $('#preroll').onchange = () => localStorage.setItem('preroll', $('#preroll').value);
$('#postroll').value = localStorage.getItem('postroll') ?? 80; $('#postroll').onchange = () => localStorage.setItem('postroll', $('#postroll').value);
$('#rate').value = localStorage.getItem('rate') ?? 1; $('#rate').onchange = () => localStorage.setItem('rate', $('#rate').value);
$('#pAll').onclick = () => playRange(0, S.dur); $('#pView').onclick = () => playRange(S.view.t0, S.view.t1); $('#stop').onclick = stopPlay;

// ---------- save / keys ----------
async function save() {
  const it = cur(), skip = $('#skip').checked, incomplete = S.markers.some(m => m === null);
  if (!skip && incomplete) { msg('Set every start and end first (or tick “skip”).'); return; }
  const words = incomplete ? [] : it.words.map((w, i) => ({start_ms: S.markers[2 * i] * 1000, end_ms: S.markers[2 * i + 1] * 1000}));
  try {
    const lab = await (await api('/api/label/' + it.uid, {method: 'POST', body: JSON.stringify({skip, note: $('#note').value, words})})).json();
    it.label = lab; it.status = lab.skip ? 'skipped' : 'done'; localStorage.removeItem('draft:' + it.uid); renderList(); msg('');
    const n = S.items.findIndex((x, i) => i > S.idx && x.status === 'todo'), any = n >= 0 ? n : S.items.findIndex(x => x.status === 'todo');
    if (any >= 0) openItem(any); else { $('#saved').textContent = 'saved ' + lab.saved_at + ' — every utterance is labeled'; }
  } catch (e) { msg('Not saved: ' + e.message); }
}
$('#save').onclick = save; $('#undo').onclick = undo;
$('#clear').onclick = () => { if (S.markers.some(m => m !== null) && confirm('Clear every marker for this utterance?')) { S.undo = []; S.markers = S.markers.map(() => null); S.target = null; changed(); } };
window.addEventListener('keydown', e => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName) && e.target.type !== 'checkbox') return;
  if (e.key === ' ') { e.preventDefault(); playing ? stopPlay() : playRange(S.view.t0, S.view.t1); }
  else if (e.key === 'Enter') { e.preventDefault(); save(); }
  else if (e.key === 'Backspace' || (e.key === 'z' && (e.ctrlKey || e.metaKey))) { e.preventDefault(); undo(); }
  else if (e.key === 'Delete' && S.hoverT !== null) { const k = hit((S.hoverT - S.view.t0) / (S.view.t1 - S.view.t0) * wave.clientWidth); if (k !== null) { e.preventDefault(); clearMarkers([k]); } }
  else if ((e.key === 'm' || e.key === 'M') && !e.ctrlKey && !e.metaKey && !e.altKey) {   // selected marker button off, next one in order on
    e.preventDefault(); const n = S.markers.length;
    if (S.target === null) { const f = S.markers.indexOf(null); S.target = f >= 0 ? f : 0; }
    else S.target = S.target + 1 < n ? S.target + 1 : null;
    renderChips(); updateStatus(); }
  else if (e.key === 'Escape') { S.target = null; renderChips(); updateStatus(); } });
document.addEventListener('click', e => { if (e.target.tagName === 'BUTTON') e.target.blur();
  if (S.target !== null && !e.target.closest('button, input, select, label, canvas, .chip, .it')) { S.target = null; renderChips(); updateStatus(); } });   // blank page background deselects   // so Space doesn't re-press the last button
init().catch(e => msg('Failed to start: ' + e.message));
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=HERE / 'data' / 'Emotion Speech Dataset')
    ap.add_argument('--align-dir', type=Path, default=HERE / 'data' / 'alignments')
    ap.add_argument('--per-emotion', type=int, default=6, help='utterances per emotion in the sample (default 6 = 30 total)')
    ap.add_argument('--seed', type=int, default=542)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--host', default='127.0.0.1')
    a = ap.parse_args()
    store = Store(a.root, a.align_dir, a.per_emotion, a.seed)
    done = sum(i['status'] != 'todo' for i in store.items())
    print(f'{len(store.order)} utterances in the sample, {done} already labeled')
    print(f'open http://localhost:{a.port}   (Ctrl+C to stop; every save is already on disk)')
    try:
        ThreadingHTTPServer((a.host, a.port), make_handler(store)).serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == '__main__':
    main()
