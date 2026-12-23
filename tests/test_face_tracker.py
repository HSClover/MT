import unittest
from types import SimpleNamespace

from src.modules.face_tracker import summarize_expressions


class FaceExpressionTests(unittest.TestCase):
    def test_combines_left_and_right_blendshapes(self):
        expressions = summarize_expressions(
            [
                SimpleNamespace(category_name="mouthSmileLeft", score=0.72),
                SimpleNamespace(category_name="mouthSmileRight", score=0.81),
                SimpleNamespace(category_name="jawOpen", score=0.55),
            ]
        )

        self.assertEqual(expressions, [("미소", 0.81), ("입 열림", 0.55)])

    def test_filters_low_scores_and_unmapped_blendshapes(self):
        expressions = summarize_expressions(
            [
                SimpleNamespace(category_name="eyeBlinkLeft", score=0.2),
                SimpleNamespace(category_name="noseSneerLeft", score=0.9),
            ]
        )

        self.assertEqual(expressions, [])


if __name__ == "__main__":
    unittest.main()
