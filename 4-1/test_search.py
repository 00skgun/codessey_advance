"""검색 동점, 미등록어, 중복 빈도 및 분류 누수 방지 검사."""
import unittest
import numpy as np
from main import tokenize, Tfidf, search


class SearchTests(unittest.TestCase):
    def test_negation(self):
        self.assertEqual(tokenize("The food wasn't good!"), ["food", "not", "good"])

    def test_train_vocabulary(self):
        v = Tfidf().fit(["good food food", "good service"])
        self.assertAlmostEqual(v.idf[v.vocab["food"]], 1 + np.log(3 / 2))
        self.assertEqual(v.counts(["food food"])[0, v.vocab["food"]], 2)
        x = v.transform(["service", "unknown", "the"])
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), [1, 0, 0])
        self.assertNotIn("unknown", v.vocab)

    def test_topk(self):
        result = search("good food service")
        self.assertEqual(len(result), 5)
        self.assertEqual(result[0][1], "Y0690")
        self.assertTrue(all(a[0] >= b[0] for a, b in zip(result, result[1:])))
        self.assertEqual(search("the"), [])
        with self.assertRaises(ValueError):
            search("food", 0)


if __name__ == "__main__":
    unittest.main()
