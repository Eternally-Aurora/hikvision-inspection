import hashlib
import hmac
import json
import os
from pathlib import Path


MANAGEMENT_ROLE = "管理"
OPERATION_ROLE = "操作"
ROLES = (MANAGEMENT_ROLE, OPERATION_ROLE)


class UserStore:
    """Small local user store for the two factory roles."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _hash_password(password, salt):
        return hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("ascii"), 120_000
        ).hex()

    @classmethod
    def _make_user(cls, username, password, role):
        salt = os.urandom(16).hex()
        return {
            "username": username,
            "role": role,
            "salt": salt,
            "password_hash": cls._hash_password(password, salt),
        }

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            users = data.get("users", [])
            if not isinstance(users, list):
                raise ValueError("users must be a list")
            return users
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return []

    def _write(self, users):
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps({"users": users}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def authenticate(self, username, password):
        username = username.strip()
        for user in self._read():
            if user.get("username") != username:
                continue
            salt = user.get("salt", "")
            expected = user.get("password_hash", "")
            actual = self._hash_password(password, salt)
            if salt and hmac.compare_digest(actual, expected):
                return {"username": username, "role": user.get("role", OPERATION_ROLE)}
            return None
        return None

    def list_users(self):
        return [
            {"username": user["username"], "role": user["role"]}
            for user in self._read()
            if user.get("username") and user.get("role") in ROLES
        ]

    def add_user(self, username, password, role):
        username = username.strip()
        if not username:
            raise ValueError("账户不能为空")
        if not password:
            raise ValueError("密码不能为空")
        if role not in ROLES:
            raise ValueError("无效的账户级别")
        users = self._read()
        if any(user.get("username") == username for user in users):
            raise ValueError("账户已存在")
        users.append(self._make_user(username, password, role))
        self._write(users)

    def change_password(self, username, password):
        if not password:
            raise ValueError("密码不能为空")
        users = self._read()
        for user in users:
            if user.get("username") == username:
                salt = os.urandom(16).hex()
                user["salt"] = salt
                user["password_hash"] = self._hash_password(password, salt)
                self._write(users)
                return
        raise ValueError("账户不存在")

    def delete_user(self, username):
        users = self._read()
        remaining = [user for user in users if user.get("username") != username]
        if len(remaining) == len(users):
            raise ValueError("账户不存在")
        if not any(user.get("role") == MANAGEMENT_ROLE for user in remaining):
            raise ValueError("至少保留一个管理账户")
        self._write(remaining)
