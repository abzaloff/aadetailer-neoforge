import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('checkpoint_picker_v011', ROOT/'aaaaaa/ad_checkpoint_picker.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class CheckpointPickerTests(unittest.TestCase):
    def setUp(self):
        self.choices = mod.checkpoint_choices(
            [r'ANIMA\model.safetensors', r'Krea 2\secretSAUCE.safetensors', r'MOSS\moss.safetensors'],
            ['model', 'secretSAUCE [1234567890]', 'moss'],
        )

    def test_native_labels_and_legacy_values(self):
        self.assertEqual(self.choices[0], (mod.SAME, mod.SAME))
        self.assertEqual(self.choices[2], (r'Krea 2\secretSAUCE.safetensors', 'secretSAUCE [1234567890]'))

    def test_search_folder_and_name_case_insensitive(self):
        self.assertEqual(mod.filter_checkpoint_choices(self.choices, 'kReA 2 sauce', mod.SAME), [self.choices[0], self.choices[2]])
        self.assertEqual(mod.filter_checkpoint_choices(self.choices, 'KREA 2/secret', mod.SAME), [self.choices[0], self.choices[2]])

    def test_filter_does_not_remove_selection(self):
        self.assertEqual(mod.filter_checkpoint_choices(self.choices, 'missing', 'moss'), [self.choices[0], self.choices[3]])
        self.assertEqual(mod.filter_checkpoint_choices(self.choices, '', 'moss'), self.choices)

    def test_duplicate_short_names_use_full_paths(self):
        paths = [r'one\same.safetensors', r'two\same.safetensors']
        self.assertEqual(mod.checkpoint_choices(paths, ['same','same'])[1:], [(p,p) for p in paths])

    def test_mismatched_lists_safe_full_path(self):
        self.assertEqual(mod.checkpoint_choices(['a','b'], ['x'])[1:], [('a','a'), ('b','b')])
