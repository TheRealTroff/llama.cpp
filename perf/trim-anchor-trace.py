#!/usr/bin/env python3
"""Keep terminal graph raw traces after a completed correctness process."""
import csv
from pathlib import Path
import sys
for directory in sys.argv[1:]:
    for idx in Path(directory).glob('g*.idx'):
        if not any(r['name']=='dflash2_lattice' for r in csv.DictReader(idx.open(), delimiter='\t')):
            idx.with_suffix('.bin').unlink()
            idx.unlink()
