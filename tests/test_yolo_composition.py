"""Check training variants and common evaluation sets without a GPU."""
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import yaml


class CompositionTests(unittest.TestCase):
    def test_full_and_small_variants(self):
        root = Path(__file__).resolve().parents[1]
        for notebook, originals, flux, flips in [
            ('07_yolo_full.ipynb', 2936, 2250, 750),
            ('08_yolo_small.ipynb', 200, 75, 25),
        ]:
            with self.subTest(notebook=notebook), tempfile.TemporaryDirectory() as tmp:
                rows = []
                for kind, count, split in [
                    ('oxford_original', originals, 'train'),
                    ('manual_original', 100, 'train'),
                    ('flux', flux, 'train'),
                    ('oxford_flip', flips, 'train'),
                    ('oxford_original', 367, 'validation'),
                    ('oxford_original', 367, 'test'),
                ]:
                    rows.extend({'id': f'{kind}_{split}_{i}', 'kind': kind,
                                 'split': split, 'path': f'/images/{kind}_{split}_{i}.jpg'}
                                for i in range(count))
                records = {row['id']: row for row in rows}
                cells = json.loads((root / 'notebooks' / notebook).read_text())['cells']
                cell = next(''.join(c['source']) for c in cells
                            if c['cell_type'] == 'code' and ''.join(c['source']).startswith('variants = {'))
                def fail_if(condition, message):
                    if condition:
                        raise ValueError(message)
                folder = Path(tmp)
                env = {'pd': pd, 'yaml': yaml, 'records': records, 'WORK': folder,
                       'RUN_DIR': folder, 'freeze_table': lambda path, df: None,
                       'fail_if': fail_if, 'display': lambda value: None}
                exec(compile(cell, notebook, 'exec'), env)
                self.assertEqual(env['sizes'], {'baseline': originals, 'manual': originals + 100,
                                                'synthetic': originals + flux + flips,
                                                'combined': originals + 100 + flux + flips})
                for part in ('val', 'test'):
                    lists = [(folder / f'{name}_{part}.txt').read_text() for name in env['variants']]
                    self.assertTrue(all(value == lists[0] for value in lists))
                    self.assertEqual(len(lists[0].splitlines()), 367)
                self.assertEqual(env['composition']['manual']['manual_original'], 100)
                self.assertEqual(env['composition']['combined']['manual_original'], 100)


if __name__ == '__main__':
    unittest.main()
