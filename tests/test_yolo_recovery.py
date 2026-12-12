"""Check both Colab notebooks without requiring a GPU or a Drive mount."""
import ast
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import uuid
import zipfile


NOTEBOOKS = Path(__file__).resolve().parents[1] / 'notebooks'


def helpers(path, root):
    env = dict(io=io, uuid=uuid, zipfile=zipfile, json=json,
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
