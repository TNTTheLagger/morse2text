import random
import unittest

from cw_text import tidy_spacing


class SpacingTests(unittest.TestCase):
    def test_split_words_are_joined(self):
        for decoded, expected in (
            ("D M3 S W D TU GM UR 3 3 9 339", "DM3SWD TU GM UR 339 339"),
            ("O H 2 B H DE G 4 F Z B", "OH2BH DE G4FZB"),
            ("T N X FER C A L L 7 3", "TNX FER CALL 73"),
        ):
            with self.subTest(decoded=decoded):
                self.assertEqual(tidy_spacing(decoded), expected)

    def test_joined_words_are_separated(self):
        self.assertEqual(tidy_spacing("CQCQDEOH2BH OH2BH K"), "CQ CQ DE OH2BH OH2BH K")
        self.assertEqual(tidy_spacing("UR 5NN5NN BK"), "UR 5NN 5NN BK")

    def test_correct_text_is_unchanged(self):
        for text in (
            "", "CQ", "VVV VVV DE OH2BH", "DEAR JOHN MY GEAR IS OLD", "DE N1MM/P K", "OP TESSA HR",
            "I AM A STUDENT IN BERLIN", "THERE IS NOTHING WRONG WITH YOUR SIGNAL",
            "DR DEAN TNX FER CALL UR RST 579 579 IN LEEDS",
            "AGE IS 67 ES LICENSED SINCE 1974", "A" * 50 + " TEST",
        ):
            with self.subTest(text=text):
                self.assertEqual(tidy_spacing(text), text)

    def test_only_spaces_change(self):
        rng = random.Random(5)
        for _ in range(200):
            text = "".join(rng.choice("ABCDEKTIRU0579?/=.   \n") for _ in range(80))
            self.assertEqual(tidy_spacing(text).replace(" ", ""), "".join(text.split()))


if __name__ == "__main__":
    unittest.main()
