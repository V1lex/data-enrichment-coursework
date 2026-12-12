"""Check both Colab notebooks without requiring a GPU or a Drive mount."""
import ast
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import uuid
import zipfile

import pandas as pd


NOTEBOOKS = Path(__file__).resolve().parents[1] / 'notebooks'


def helpers(path, root):
    env = dict(io=io, uuid=uuid, zipfile=zipfile, json=json, hashlib=hashlib, pd=pd, Path=Path,
               RUN_DIR=root, EPOCHS=3, signature='original')
    notebook = json.loads(path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(tree, str(path), 'exec'), env)
    return env


class RecoveryTests(unittest.TestCase):
    def test_synthetic_mix_and_parent_isolation(self):
        for notebook, expected in [('07_yolo_full.ipynb', (2250, 750)),
                                   ('08_yolo_small.ipynb', (75, 25))]:
            with self.subTest(notebook=notebook):
                path = NOTEBOOKS / notebook
                env = helpers(path, NOTEBOOKS)
                config = {}
                for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
                    if cell['cell_type'] != 'code':
                        continue
                    for stmt in ast.parse(''.join(cell['source'])).body:
                        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                            key = stmt.targets[0].id
                            if key in ('FLUX_COUNTS', 'FLIP_COUNTS', 'variants'):
                                config[key] = ast.literal_eval(stmt.value)
                flux, flips = config['FLUX_COUNTS'], config['FLIP_COUNTS']
                self.assertEqual((sum(flux.values()), sum(flips.values())), expected)
                self.assertEqual(flux['cat'] + flips['cat'], flux['dog'] + flips['dog'])
                for name, kinds in config['variants'].items():
                    additions = {'flux', 'oxford_flip'}
                    self.assertEqual(kinds & additions, additions if name in ('synthetic', 'combined') else set())
                env['train_ids'] = {'train'}
                for parents in (['validation'], ['test'], ['train', 'train']):
                    with self.assertRaises(ValueError):
                        env['register_flips'](None, parents)

    def test_only_unchanged_variants_migrate(self):
        for notebook in ('07_yolo_full.ipynb', '08_yolo_small.ipynb'):
            with self.subTest(notebook=notebook), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                old, new = root / 'seed42_v1', root / 'seed42_v2'
                local = root / 'runtime'
                (local / 'weights').mkdir(parents=True)
                for run in (old, new):
                    for name in ('baseline', 'manual', 'synthetic', 'combined'):
                        (run / name).mkdir(parents=True)
                    extra = 'flux' if run == old else 'oxford_flip'
                    (run / 'images.csv').write_text(
                        f'id,kind,box\nA,oxford_original,1\nB,manual_original,2\nC,{extra},3\n')
                env = helpers(NOTEBOOKS / notebook, old)
                env['variants'] = dict(baseline={'oxford_original'},
                                       manual={'oxford_original', 'manual_original'})

                def settings(run):
                    return dict(model='yolo11n.yaml', options={}, ultralytics='8.3.218',
                                files={'evaluation_split.csv': 'same', 'baseline_train.csv': 'same',
                                       'manual_train.csv': 'same',
                                       'images.csv': env['sha256_file'](run / 'images.csv')})

                raw = json.dumps(settings(old)).encode()
                (old / 'settings.json').write_bytes(raw)
                env['signature'] = hashlib.sha256(raw).hexdigest()
                for name in ('baseline', 'manual', 'synthetic', 'combined'):
                    env['write_slot'](name, 2, *([old / 'images.csv'] * 3))
                env.update(RUN_DIR=new, settings=settings(new), signature='new')
                for name in ('baseline', 'manual'):
                    self.assertEqual(env['import_v1'](name, local), 2)
                    self.assertEqual(env['restore_epoch'](name, new / name, local), 2)
                for name in ('synthetic', 'combined'):
                    self.assertEqual(env['import_v1'](name, local), 0)
                    self.assertFalse(list((new / name).iterdir()))
                env['settings']['files']['baseline_train.csv'] = 'changed'
                with self.assertRaises(ValueError):
                    env['import_v1']('baseline', local)

    def test_handoff_and_corrupt_archive(self):
        for notebook in ('07_yolo_full.ipynb', '08_yolo_small.ipynb'):
            with self.subTest(notebook=notebook), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = root / 'baseline'
                folder.mkdir()
                env = helpers(NOTEBOOKS / notebook, root)
                trainer = SimpleNamespace(args=SimpleNamespace(name='baseline'),
                                          last=root / 'last.pt', best=root / 'best.pt',
                                          csv=root / 'results.csv')
                trainer.best.write_bytes(b'best from epoch one')
                for epoch in range(3):
                    trainer.epoch = epoch
                    trainer.last.write_bytes(bytes([epoch + 1]))
                    trainer.csv.write_text(str(epoch + 1))
                    env['save_epoch'](trainer)

                self.assertEqual(len(list(folder.glob('*.zip'))), 2)
                local = root / 'other_runtime'
                (local / 'weights').mkdir(parents=True)
                restore = env['restore_epoch']
                self.assertEqual(restore('baseline', folder, local), 3)
                self.assertEqual((local / 'weights/last.pt').read_bytes(), bytes([3]))
                (folder / 'slot_1.zip').write_bytes(b'interrupted')
                self.assertEqual(restore('baseline', folder, local), 2)
                self.assertEqual((local / 'weights/last.pt').read_bytes(), bytes([2]))
                self.assertEqual((local / 'weights/best.pt').read_bytes(), trainer.best.read_bytes())
                self.assertEqual((local / 'results.csv').read_text(), '2')

                env['signature'] = 'another dataset'
                with self.assertRaises(ValueError):
                    restore('baseline', folder, local)
                (folder / 'slot_0.zip').write_bytes(b'interrupted')
                with self.assertRaises(RuntimeError):
                    restore('baseline', folder, local)


if __name__ == '__main__':
    unittest.main()
