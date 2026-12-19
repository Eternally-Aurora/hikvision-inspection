from datetime import datetime, timedelta
import os
from pathlib import Path
import sys
import tempfile
import unittest

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monthly_reports import (
    export_monthly_workbooks,
    purge_expired_images,
    save_detection_images,
    three_months_before,
)


class MonthlyReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_export_creates_one_workbook_per_month_in_image_folder(self):
        records = [
            {
                "time": "2026-10-05T08:09:10.123",
                "job": 1,
                "order_no": "A-100",
                "recipe_name": "产品A",
                "result": "GO",
                "ratio": 0.125,
                "mean_gray": 180.5,
                "elapsed_ms": 25,
                "config": {"method": "text"},
                "image": "a.jpg",
            },
            {
                "time": "2026-10-06T11:12:13.456",
                "job": 2,
                "order_no": "A-101",
                "recipe_name": "产品A",
                "result": "NG",
                "ratio": 0.05,
                "config": {"method": "gray"},
                "image": "b.jpg",
            },
            {
                "time": "2026-11-01T00:00:00.000",
                "job": 3,
                "result": "GO",
                "config": {},
            },
        ]
        output = export_monthly_workbooks(self.root, records)
        self.assertEqual([count for _, count in output], [2, 1])
        self.assertEqual(
            [Path(path).relative_to(self.root).as_posix() for path, _ in output],
            ["captures/2026-10/2026-10.xlsx", "captures/2026-11/2026-11.xlsx"],
        )

        workbook = load_workbook(output[0][0], data_only=True)
        sheet = workbook["检测记录"]
        self.assertEqual(sheet.max_row, 3)
        self.assertEqual(sheet.cell(1, 1).value, "拍摄时间")
        self.assertEqual(sheet.cell(2, 2).value, "A-100")
        self.assertEqual(sheet.cell(2, 6).value, 0.125)
        self.assertEqual(sheet.cell(sheet.max_row, 2).value, "A-101")
        self.assertEqual(sheet.freeze_panes, "A2")
        workbook.close()

        updated = export_monthly_workbooks(self.root, records)
        self.assertEqual(updated, output)
        self.assertEqual(len(list((self.root / "captures" / "2026-10").glob("*.xlsx"))), 1)

    def test_capture_images_use_month_folder_and_second_precision_names(self):
        import cv2
        import numpy as np

        image = np.full((24, 32), 120, dtype=np.uint8)
        timestamp = datetime(2026, 10, 20, 14, 5, 6, 987654)
        first = save_detection_images(
            self.root, timestamp, 7, "NG", image)
        second = save_detection_images(
            self.root, timestamp, 7, "NG", image)
        self.assertEqual(Path(first["image"]).parent.name, "2026-10")
        self.assertIn("2026-10-20_14-05-06_000007_NG", Path(first["image"]).name)
        self.assertEqual(set(first), {"image"})
        self.assertNotEqual(first["image"], second["image"])
        loaded = cv2.imread(first["image"], cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(loaded)

    def test_go_does_not_save_any_image(self):
        import numpy as np

        image = np.full((24, 32), 120, dtype=np.uint8)
        saved = save_detection_images(
            self.root, datetime(2026, 10, 20), 1, "GO", image)
        self.assertEqual(saved, {})
        self.assertFalse((self.root / "captures").exists())

    def test_three_month_cutoff_uses_calendar_months(self):
        self.assertEqual(
            three_months_before(datetime(2026, 10, 31, 12)),
            datetime(2026, 7, 31, 12),
        )
        self.assertEqual(
            three_months_before(datetime(2026, 5, 31, 12)),
            datetime(2026, 2, 28, 12),
        )

    def test_retention_deletes_expired_images_but_keeps_recent_images_and_reports(self):
        capture_dir = self.root / "captures" / "2026-10"
        capture_dir.mkdir(parents=True)
        old_image = capture_dir / "old_raw.jpg"
        recent_image = capture_dir / "recent_raw.jpg"
        old_mask = capture_dir / "old_mask.png"
        report = capture_dir / "2026-10.xlsx"
        for path in (old_image, recent_image, old_mask, report):
            path.write_bytes(b"test")
        now = datetime(2026, 10, 22, 12)
        cutoff = three_months_before(now).timestamp()
        os.utime(old_image, (cutoff - 1, cutoff - 1))
        os.utime(old_mask, (cutoff - 1, cutoff - 1))
        os.utime(recent_image, (cutoff + 1, cutoff + 1))

        self.assertEqual(purge_expired_images(self.root, now=now), 2)
        self.assertFalse(old_image.exists())
        self.assertFalse(old_mask.exists())
        self.assertTrue(recent_image.exists())
        self.assertTrue(report.exists())

    def test_invalid_timestamp_does_not_create_workbooks(self):
        with self.assertRaises(ValueError):
            export_monthly_workbooks(self.root, [{"time": "not-a-time"}])
        self.assertFalse((self.root / "captures").exists())


if __name__ == "__main__":
    unittest.main()
