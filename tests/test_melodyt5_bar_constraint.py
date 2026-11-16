"""Small parser regressions; no pretrained weights or generation needed."""
import unittest
from pocs.melodyt5.engine import check_next_bar, check_continuation_activity


class BarConstraintTests(unittest.TestCase):
    prefix = "L:1/16\nM:4/4\nK:C\n| C16 | D16 |"

    def test_four_beats_and_full_rest_are_accepted(self):
        check_next_bar(self.prefix, "", " E4 F4 G4 A4 |", 3)
        check_next_bar(self.prefix, " E16 |", " z16 |", 4)

    def test_short_long_and_multiple_bars_are_rejected(self):
        for proposed in (" c2 e2 d4 e4 d2 |", " z4 A4 A4 c4 B4 |", " C16 | D16 |"):
            with self.subTest(proposed=proposed), self.assertRaises(ValueError):
                check_next_bar(self.prefix, "", proposed, 3)

    def test_one_rest_bar_allowed_but_two_consecutive_rejected(self):
        check_continuation_activity(self.prefix, " E16 |", " z16 |", 2, True)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            check_continuation_activity(self.prefix, " E16 | z16 |", " z16 |", 2)

    def test_sparse_final_rejected_but_long_notes_allowed(self):
        with self.assertRaisesRegex(ValueError, "sparse"):
            check_continuation_activity(self.prefix, " E z15 |", " F z15 |", 2, True)
        check_continuation_activity(self.prefix, " E16 |", " F16 |", 2, True)


if __name__ == "__main__":
    unittest.main()
