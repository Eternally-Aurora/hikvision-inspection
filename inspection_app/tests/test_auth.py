from pathlib import Path
import tempfile
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auth import MANAGEMENT_ROLE, OPERATION_ROLE, UserStore


class UserStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = UserStore(Path(self.temp.name) / "users.json")

    def tearDown(self):
        self.temp.cleanup()

    def test_no_default_credentials_are_created(self):
        self.assertEqual(self.store.list_users(), [])
        self.assertFalse(self.store.path.exists())
        self.assertIsNone(self.store.authenticate("admin", "unknown-password"))
        self.store.add_user("admin", "chosen-password", MANAGEMENT_ROLE)
        self.assertEqual(
            self.store.authenticate("admin", "chosen-password"),
            {"username": "admin", "role": MANAGEMENT_ROLE},
        )

    def test_operation_user_and_password_change(self):
        self.store.add_user("operator", "secret", OPERATION_ROLE)
        self.assertEqual(
            self.store.authenticate("operator", "secret")["role"],
            OPERATION_ROLE,
        )
        self.store.change_password("operator", "new-secret")
        self.assertIsNone(self.store.authenticate("operator", "secret"))
        self.assertIsNotNone(self.store.authenticate("operator", "new-secret"))

    def test_last_manager_is_protected(self):
        self.store.add_user("admin", "chosen-password", MANAGEMENT_ROLE)
        self.store.add_user("manager2", "secret", MANAGEMENT_ROLE)
        self.store.delete_user("manager2")
        with self.assertRaises(ValueError):
            self.store.delete_user("admin")
        self.store.add_user("operator", "secret", OPERATION_ROLE)
        with self.assertRaises(ValueError):
            self.store.delete_user("admin")


if __name__ == "__main__":
    unittest.main()
