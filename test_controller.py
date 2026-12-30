import unittest

from udoc.controller import STAGE_ORDER, resolve_stages


class StageResolutionTests(unittest.TestCase):
    def test_single_stage_adds_prerequisites_in_workflow_order(self):
        self.assertEqual(
            resolve_stages(["track1_train"]),
            ("setup", "track1_data", "model", "track1_train"),
        )

    def test_all_selects_every_stage(self):
        self.assertEqual(resolve_stages(["all"]), STAGE_ORDER)

    def test_unknown_stage_fails_with_available_names(self):
        with self.assertRaisesRegex(ValueError, "Unknown UDoc stage"):
            resolve_stages(["not_a_stage"])


if __name__ == "__main__":
    unittest.main()
