"""Headless check: runs every notebook code cell in order, then section4_cells.py.
Usage (from 545/):  [CELLS=section5_cells.py] python3 -I scratchpad/run_section4.py [last_scratchpad_cell]
Figures are written to the directory in $S4_FIGS (default: the system temp dir), not into the repo.
"""
import json, os, pathlib, re, sys, tempfile, time, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = pathlib.Path(__file__).resolve().parent
figs = pathlib.Path(os.environ.get('S4_FIGS', tempfile.gettempdir()))
nb = json.load(open(here.parent / 'forced_alignment.ipynb'))
ns = {}
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if c['cell_type'] == 'code' and src.strip():
        exec(src, ns)
plt.close('all')
print('\n######## scratchpad cells ########\n')

text = (here / os.environ.get('CELLS', 'section4_cells.py')).read_text()
parts = re.split(r'^# %% \[CELL (\d+)\].*$', text, flags=re.M)
last = int(sys.argv[1]) if len(sys.argv) > 1 else 999
for n, body in zip(parts[1::2], parts[2::2]):
    if int(n) > last: break
    print(f'--- cell {n} ---'); t0 = time.time()
    exec(body, ns)
    for k, num in enumerate(plt.get_fignums()):
        plt.figure(num).savefig(figs / f's4_fig_cell{n}_{k}.png', dpi=80); plt.close(num)
    print(f'({time.time() - t0:.1f}s)\n')
