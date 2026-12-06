"""Runs the notebook's code cells up to where section 4 starts, then scratchpad/section4_cells.py, headlessly.
Usage (from 545/):  python3 scratchpad/run_section4.py [last_cell_to_run]   -- figures saved to scratchpad/s4_fig*.png
"""
import json, pathlib, re, sys, time, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here = pathlib.Path(__file__).resolve().parent
nb = json.load(open(here.parent / 'forced_alignment.ipynb'))
ns = {'np': np}                                   # the notebook's import cell needs `import numpy as np`; assume it has it
for c in nb['cells']:
    src = ''.join(c['source'])
    if c['cell_type'] != 'code' or not src.strip():
        continue
    if "DATA_ROOT = Path(" in src:                # the notebook's own section-4 config cell: stop, our cells take over from here
        break
    exec(src, ns)
plt.close('all')
print('\n######## SECTION 4 ########\n')

text = (here / 'section4_cells.py').read_text()
parts = re.split(r'^# %% \[CELL (\d+)\].*$', text, flags=re.M)
last = int(sys.argv[1]) if len(sys.argv) > 1 else 999
for n, body in zip(parts[1::2], parts[2::2]):
    if int(n) > last: break
    print(f'--- cell {n} ---'); t0 = time.time()
    exec(body, ns)
    for k, num in enumerate(plt.get_fignums()):
        plt.figure(num).savefig(here / f's4_fig_cell{n}_{k}.png', dpi=80); plt.close(num)
    print(f'({time.time() - t0:.1f}s)\n')
