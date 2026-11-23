import ast
import json
from pathlib import Path
import tempfile
import unittest

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/05_image_training_resume.ipynb'


def load_selector():
    notebook = json.loads(NOTEBOOK.read_text())
    source = next(''.join(cell['source']) for cell in notebook['cells']
                  if 'RESUME_SOURCE_RUN_ID =' in ''.join(cell.get('source', [])))
    tree = ast.parse(source)
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == 'resolve_resume_source']
    if not functions:
        return None
    namespace = {'Path': Path, 'json': json}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), 'exec'), namespace)
    return namespace['resolve_resume_source']


class ResumeSourceTests(unittest.TestCase):
    def test_follows_repeated_resumptions(self):
        select = load_selector()
        self.assertIsNotNone(select, 'Resume source selection must follow later runs')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, parent in [('old', None), ('middle', 'old'), ('new', 'middle')]:
                path = root / name
                path.mkdir()
                if parent:
                    (path / 'recovery_parent.json').write_text(json.dumps({'source_run_id': parent}))
            self.assertEqual(select(root, 'old'), 'new')

    def test_refuses_ambiguous_branches(self):
        select = load_selector()
        self.assertIsNotNone(select)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, parent in [('old', None), ('a', 'old'), ('b', 'old')]:
                path = root / name
                path.mkdir()
                if parent:
                    (path / 'recovery_parent.json').write_text(json.dumps({'source_run_id': parent}))
            with self.assertRaisesRegex(RuntimeError, 'a.*b'):
                select(root, 'old')


if __name__ == '__main__':
    unittest.main()
