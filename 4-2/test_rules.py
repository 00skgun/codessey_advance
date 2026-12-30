"""정규화, 오검출과 부정 범위 검사."""
import unittest
from extract import extract
from sentiment import analyze


class RuleTests(unittest.TestCase):
    def test_examples(self):
        found = extract("A.b+lab@EXAMPLE.ORG 02-123-4567 03112345678 010.1234.5678")
        self.assertEqual(found["email"], ["A.b+lab@example.org"])
        self.assertEqual(found["phone"], ["02-123-4567", "031-1234-5678", "010-1234-5678"])

    def test_date_and_url(self):
        found = extract("2024/2/29 2025-2-29 <https://example.org/2025/01/10?q=2>")
        self.assertEqual(found["date"], ["2024-02-29"])
        self.assertEqual(found["url"], ["https://example.org/2025/01/10?q=2"])

    def test_money(self):
        found = extract("1억 2천만원, 10,000원, $100")
        self.assertEqual([e["amount"] for e in found["money"]], [120000000, 10000, 100])
        self.assertEqual(found["money"][-1]["currency"], "USD")

    def test_sentiment(self):
        for phrase, score in [("매우 좋다", 3), ("안 좋다", -2), ("나쁘지 않았다", 2),
                             ("좋지 않은 것은 아니다", 2), ("매우. 좋다", 2),
                             ("정말 맛있지 않았어요", -3), ("", 0)]:
            with self.subTest(phrase=phrase):
                self.assertEqual(analyze(phrase)["score"], score)


if __name__ == "__main__":
    unittest.main()
