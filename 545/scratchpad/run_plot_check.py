"""Runs toy_data_cells.py then plot_ctc_cell.py headlessly, saving the figure to the scratchpad."""
import json, pathlib, sys, matplotlib
matplotlib.use('Agg')
here = pathlib.Path(__file__).resolve().parent
nb = json.load(open(here.parent / 'forced_alignment.ipynb'))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
ns = {}
exec(next(c for c in code if 'import torch' in c), ns)
exec(next(c for c in code if c.lstrip().startswith('def CTC(')), ns)
exec((here / 'toy_data_cells.py').read_text(), ns)
src = (here / 'plot_ctc_cell.py').read_text()
if len(sys.argv) > 1: src = src.replace("utt = 'SI1658'", f"utt = '{sys.argv[1]}'")
src = src.replace('plt.show()', f"plt.savefig(r'{here}/ctc_lattice_check.png', dpi=80)")
exec(src, ns)
