"""Executes every code cell of forced_alignment.ipynb in order (like Run All), reporting per-cell errors instead of stopping.
Usage (from 545/):  python3 scratchpad/run_notebook_cells.py [--np] [--quiet]   (--np pre-imports numpy as np)"""
import json, sys, io, contextlib, traceback, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ns = {}
if '--np' in sys.argv:
    import numpy as np; ns['np'] = np
nb = json.load(open('forced_alignment.ipynb'))
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    if c['cell_type'] != 'code' or not src.strip(): continue
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf): exec(src, ns)
        status = 'ok'
    except Exception as e:
        status = f'ERROR {type(e).__name__}: {e}'
    plt.close('all')
    print(f'cell {i:2d}: {status}')
    if '--quiet' not in sys.argv and status == 'ok' and buf.getvalue().strip():
        print('   ' + buf.getvalue().strip().replace('\n', '\n   ')[:600])
