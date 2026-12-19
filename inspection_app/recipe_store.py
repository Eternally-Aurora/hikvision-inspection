import json
from pathlib import Path
import uuid


class RecipeStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.active_path = self.directory / "active.json"

    @staticmethod
    def _normalize(recipe):
        recipe = dict(recipe)
        name = str(recipe.get("name", "")).strip()
        if not name:
            raise ValueError("配方名称不能为空")
        detection = recipe.get("detection")
        if not isinstance(detection, dict):
            raise ValueError("配方缺少检测参数")
        prefixes = recipe.get("barcode_prefixes", [])
        if not isinstance(prefixes, list):
            raise ValueError("条码前缀必须是列表")
        prefixes = list(dict.fromkeys(
            str(prefix).strip() for prefix in prefixes if str(prefix).strip()
        ))
        if any(len(prefix) > 128 for prefix in prefixes):
            raise ValueError("条码前缀长度不能超过 128 个字符")
        recipe["id"] = str(recipe.get("id") or uuid.uuid4().hex)
        recipe["name"] = name
        recipe["version"] = int(recipe.get("version", 1))
        recipe["detection"] = detection
        recipe["timeout_ms"] = int(recipe.get("timeout_ms", 3000))
        recipe["delay_s"] = float(recipe.get("delay_s", 0))
        recipe["barcode_prefixes"] = prefixes
        return recipe

    def _path(self, recipe_id):
        recipe_id = str(recipe_id)
        if not recipe_id or Path(recipe_id).name != recipe_id:
            raise ValueError("无效的配方编号")
        return self.directory / f"{recipe_id}.json"

    def list(self):
        recipes = []
        for path in self.directory.glob("*.json"):
            if path == self.active_path:
                continue
            try:
                recipes.append(self._normalize(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
        return sorted(recipes, key=lambda recipe: recipe["name"].casefold())

    def get(self, recipe_id):
        try:
            recipe = json.loads(self._path(recipe_id).read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError("配方不存在") from exc
        return self._normalize(recipe)

    def save(self, recipe):
        recipe = self._normalize(recipe)
        target = self._path(recipe["id"])
        temporary = target.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(target)
        return recipe

    def delete(self, recipe_id):
        if self.get_active_id() == str(recipe_id):
            raise ValueError("不能删除当前正在使用的配方")
        if len(self.list()) <= 1:
            raise ValueError("至少保留一套配方")
        path = self._path(recipe_id)
        if not path.exists():
            raise ValueError("配方不存在")
        path.unlink()

    def get_active_id(self):
        try:
            active = json.loads(self.active_path.read_text(encoding="utf-8"))
            return active.get("recipe_id")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def set_active(self, recipe_id):
        recipe = self.get(recipe_id)
        temporary = self.active_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps({"recipe_id": recipe["id"]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.active_path)
        return recipe

    def match_barcode(self, barcode):
        matches = [
            (prefix, recipe)
            for recipe in self.list()
            for prefix in recipe["barcode_prefixes"]
            if barcode.startswith(prefix)
        ]
        if not matches:
            return None
        longest = max(len(prefix) for prefix, _ in matches)
        best = {recipe["id"]: recipe for prefix, recipe in matches if len(prefix) == longest}
        return next(iter(best.values())) if len(best) == 1 else None

    def has_barcode_prefixes(self):
        return any(recipe["barcode_prefixes"] for recipe in self.list())
