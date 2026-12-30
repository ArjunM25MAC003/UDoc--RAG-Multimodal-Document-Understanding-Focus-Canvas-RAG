import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from udoc.artifacts import (
    atomic_torch_save,
    atomic_write_text,
    checkpoint_signature,
    is_completed_checkpoint,
    load_compatible_checkpoint,
)


class ArtifactTests(unittest.TestCase):
    def test_signature_is_stable_and_changes_with_settings(self):
        self.assertEqual(checkpoint_signature({"a": 1, "b": 2}), checkpoint_signature({"b": 2, "a": 1}))
        self.assertNotEqual(checkpoint_signature({"a": 1}), checkpoint_signature({"a": 2}))

    def test_completed_checkpoint_requires_matching_signature_and_enough_epochs(self):
        self.assertTrue(is_completed_checkpoint(
            {"training_signature": "run-a", "completed_epochs": 5, "state_dict": {}}, "run-a", 5
        ))
        self.assertFalse(is_completed_checkpoint(
            {"training_signature": "run-a", "completed_epochs": 4, "state_dict": {}}, "run-a", 5
        ))
        self.assertFalse(is_completed_checkpoint(
            {"training_signature": "run-b", "completed_epochs": 5, "state_dict": {}}, "run-a", 5
        ))
        self.assertFalse(is_completed_checkpoint(None, "run-a", 1))

    def test_atomic_torch_save_replaces_destination(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.save = lambda payload, path: Path(path).write_bytes(payload)
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"torch": fake_torch}):
            destination = Path(folder) / "state.pt"
            atomic_torch_save(b"valid", destination)
            self.assertEqual(destination.read_bytes(), b"valid")
            self.assertEqual(list(Path(folder).iterdir()), [destination])

    def test_checkpoint_loader_rejects_mismatched_signature(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.load = lambda *args, **kwargs: {"signature": "old"}
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                load_compatible_checkpoint("unused.pt", "new", map_location="cpu")

    def test_atomic_text_write_replaces_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "progress.jsonl"
            destination.write_text("partial", encoding="utf-8")
            atomic_write_text("complete\n", destination)
            self.assertEqual(destination.read_text(encoding="utf-8"), "complete\n")
            self.assertEqual(list(Path(folder).iterdir()), [destination])


if __name__ == "__main__":
    unittest.main()
