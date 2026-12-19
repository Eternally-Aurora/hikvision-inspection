from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recipe_store import RecipeStore


def recipe(name, prefixes=(), recipe_id=None):
    return {
        "id": recipe_id,
        "name": name,
        "detection": {"method": "gray", "roi": None},
        "barcode_prefixes": list(prefixes),
    }


class RecipeStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = RecipeStore(Path(self.temp.name) / "recipes")
        self.first = self.store.save(recipe("默认"))
        self.store.set_active(self.first["id"])

    def tearDown(self):
        self.temp.cleanup()

    def test_recipes_are_independent_and_active_is_separate(self):
        second = self.store.save(recipe("产品A", ["A-"]))
        self.assertEqual({r["name"] for r in self.store.list()}, {"默认", "产品A"})
        self.assertEqual(self.store.get_active_id(), self.first["id"])
        self.assertEqual(self.store.get(second["id"])["barcode_prefixes"], ["A-"])

    def test_barcode_uses_longest_unique_prefix(self):
        broad = self.store.save(recipe("通用", ["A"]))
        exact = self.store.save(recipe("产品A", ["A-001"]))
        self.assertEqual(self.store.match_barcode("A-001-99")["id"], exact["id"])
        self.assertEqual(self.store.match_barcode("A-999")["id"], broad["id"])
        self.assertIsNone(self.store.match_barcode("B-100"))

    def test_equal_best_prefixes_are_ambiguous_and_cannot_be_activated_by_scan(self):
        self.store.save(recipe("产品A", ["A-"]))
        self.store.save(recipe("产品B", ["A-"]))
        self.assertIsNone(self.store.match_barcode("A-123"))

    def test_cannot_delete_active_or_last_recipe(self):
        other = self.store.save(recipe("备用"))
        with self.assertRaises(ValueError):
            self.store.delete(self.first["id"])
        self.store.set_active(other["id"])
        self.store.delete(self.first["id"])
        with self.assertRaises(ValueError):
            self.store.delete(other["id"])


if __name__ == "__main__":
    unittest.main()
