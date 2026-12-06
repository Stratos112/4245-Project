"""Runs scratchpad/toy_data_cells.py against the REAL notebook code (cells 2 and 5), so what I hand over is tested.
Usage (from 545/):  python3 scratchpad/run_check.py
"""
import json, pathlib

here = pathlib.Path(__file__).resolve().parent
nb = json.load(open(here.parent / 'forced_alignment.ipynb'))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
imports_cell = next(c for c in code if 'import torch' in c)
ctc_cell = next(c for c in code if c.lstrip().startswith('def CTC('))

ns = {}
exec(imports_cell, ns)
exec(ctc_cell, ns)
exec((here / 'toy_data_cells.py').read_text(), ns)
