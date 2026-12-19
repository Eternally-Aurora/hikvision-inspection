from pathlib import Path
from dataclasses import replace
import gc
import socket
import sys
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main
from detector import DetectionConfig


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_data = main.DATA
        main.DATA = Path(self.temp.name)
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = main.InspectionApp(self.root)
        self.app.source = "file"
        self.app.config = DetectionConfig(threshold=150, min_ratio=0.1, max_ratio=0.6)
        self.app.offline_image = np.full((100, 100), 30, np.uint8)
        self.app.auto_ack.set(False)
        self.app.connect()

    def test_startup_connection_does_not_require_login(self):
        calls = []
        self.app.plc.connected = False
        self.app.source = "hik"
        self.app.connect = lambda: calls.append("connect")
        self.app.startup_connect()
        self.assertEqual(calls, ["connect"])
        self.assertFalse(hasattr(self.app, "current_user"))
        self.assertEqual(self.app.user_text.get(), "运行：免登录")

    def test_startup_camera_failure_schedules_retry(self):
        self.app.plc.connected = False
        self.app.source = "hik"
        self.app.cancel_timer("startup_connect_timer")
        self.app.startup_connect_attempt = 1
        self.app.schedule_startup_connect_retry()
        self.assertIsNotNone(self.app.startup_connect_timer)
        self.assertIn("2 秒后重试", self.app.status_text.get())

    def test_startup_tcp_listener_uses_default_port_without_stopping_camera_retry(self):
        retry_timer = self.root.after(30000, lambda: None)
        self.app.startup_connect_timer = retry_timer
        with patch.object(self.app.tcp_plc, "start") as start:
            self.app.startup_tcp_listener()
        start.assert_called_once_with(2000)
        self.assertEqual(self.app.startup_connect_timer, retry_timer)

    def test_selected_camera_identity_is_saved_for_unattended_reconnect(self):
        self.app.selected_device = ("SERIAL-01", "192.0.2.101")
        self.app.save_hardware_settings()
        saved = __import__("json").loads((main.DATA / "hardware.json").read_text(
            encoding="utf-8"))
        self.assertEqual(saved, {
            "camera_serial": "SERIAL-01",
            "camera_address": "192.0.2.101",
        })

    def pump(self, condition, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.root.update()
            if condition():
                return
            time.sleep(0.01)
        self.fail("GUI workflow timed out")

    def tearDown(self):
        self.app.close()
        self.pump(lambda: self.app.closed)
        self.app.executor.shutdown(wait=True)
        self.app = None
        self.root = None
        gc.collect()
        main.DATA = self.old_data
        self.temp.cleanup()

    def test_go_ng_records_and_ack(self):
        self.app.offline_image[20:80, 25:75] = 220
        self.app.pulse()
        self.pump(lambda: self.app.plc.done)
        self.assertEqual(self.app.result_text.get(), "GO")
        self.assertEqual(self.app.result_label.cget("fg"), "#24c66d")
        self.assertTrue(self.app.plc.result)
        self.pump(lambda: not self.app.plc.trigger)
        self.app.acknowledge()
        self.pump(lambda: self.app.plc.ready)
        self.app.offline_image[:] = 30
        self.app.pulse()
        self.pump(lambda: self.app.plc.done)
        self.assertEqual(self.app.result_text.get(), "NG")
        self.assertEqual(self.app.result_label.cget("fg"), "#ef3948")
        self.assertFalse(self.app.plc.result)
        self.pump(lambda: self.app.storage_pending == 0)
        self.assertEqual(len(self.app.records), 2)
        self.assertEqual(self.app.records[-1]["recipe_id"], self.app.active_recipe_id)
        self.assertEqual(self.app.records[-1]["recipe_name"], self.app.active_recipe_name)
        self.assertEqual(len(list(main.DATA.glob("captures/*/*.jpg"))), 1)
        self.assertEqual(len(list(main.DATA.glob("captures/*/*.png"))), 0)
        self.assertTrue(all(
            "_NG_" in path.name for path in main.DATA.glob("captures/*/*.*")
            if path.suffix.lower() in (".jpg", ".png")
        ))
        self.assertEqual(
            {path.parent.name for path in main.DATA.glob("captures/*/*_raw.jpg")},
            {self.app.records[0]["time"][:7]},
        )
        self.assertEqual(len((main.DATA / "records.jsonl").read_text(
            encoding="utf-8").splitlines()), 2)

    def test_capture_failure_has_fault_without_done(self):
        self.app.source = "hik"
        self.app.config = replace(
            self.app.config,
            box_corners=((5, 5), (95, 5), (95, 95), (5, 95)),
        )
        def fail(timeout):
            raise RuntimeError("test capture timeout")
        self.app.camera.capture = fail
        self.app.pulse()
        self.pump(lambda: self.app.plc.fault)
        self.assertFalse(self.app.plc.done)
        self.assertIsNone(self.app.plc.result)
        self.assertEqual(self.app.result_text.get(), "FAULT")
        self.assertEqual(self.app.records, [])

    def test_auto_ack_finishes_handshake(self):
        self.app.auto_ack.set(True)
        self.app.pulse()
        self.pump(lambda: len(self.app.records) == 1 and self.app.plc.ready)
        self.assertFalse(self.app.plc.done)
        self.assertFalse(self.app.plc.ack)

    def tcp_connect(self):
        self.app.tcp_plc.start(0, "127.0.0.1")
        client = socket.create_connection(("127.0.0.1", self.app.tcp_plc.port), timeout=2)
        self.addCleanup(client.close)
        self.pump(lambda: self.app.tcp_session is not None)
        return client

    def tcp_read(self, client):
        client.setblocking(False)
        collected = bytearray()
        def received():
            try:
                byte = client.recv(1)
                if byte:
                    collected.extend(byte)
            except BlockingIOError:
                pass
            return bool(collected)
        self.pump(received)
        return bytes(collected)

    def test_tcp_one_byte_go_ng_request_response(self):
        client = self.tcp_connect()
        self.app.offline_image[20:80, 25:75] = 220
        client.sendall(b"\x01")
        self.assertEqual(self.tcp_read(client), b"\x01")
        self.assertEqual(self.app.result_text.get(), "GO")
        self.assertTrue(self.app.plc.ready)
        self.app.offline_image[:] = 30
        client.sendall(b"\x01")
        self.assertEqual(self.tcp_read(client), b"\x02")
        self.assertEqual(self.app.result_text.get(), "NG")
        self.assertFalse(self.app.plc.result)

    def test_tcp_capture_fault_returns_two(self):
        client = self.tcp_connect()
        self.app.source = "hik"
        self.app.config = replace(
            self.app.config,
            box_corners=((5, 5), (95, 5), (95, 95), (5, 95)),
        )
        def fail(timeout):
            raise RuntimeError("test capture timeout")
        self.app.camera.capture = fail
        client.sendall(b"\x01")
        self.assertEqual(self.tcp_read(client), b"\x02")
        self.assertTrue(self.app.plc.fault)

    def test_tcp_busy_request_returns_two_without_another_capture(self):
        client = self.tcp_connect()
        self.app.delay_s = 0.2
        client.sendall(b"\x01")
        self.pump(lambda: self.app.plc.busy)
        sequence = self.app.plc.sequence
        client.sendall(b"\x01")
        self.assertEqual(self.tcp_read(client), b"\x02")
        self.assertEqual(self.app.plc.sequence, sequence)
        self.pump(lambda: self.app.plc.ready)

    def test_tcp_manual_buttons_do_not_steal_request(self):
        self.tcp_connect()
        self.app.pulse()
        self.assertEqual(self.app.plc.sequence, 0)
        self.assertFalse(self.app.plc.trigger)

    def test_close_waits_for_inflight_work(self):
        self.app.delay_s = 0.15
        self.app.pulse()
        self.app.close()
        self.assertFalse(self.app.closed)
        self.pump(lambda: self.app.closed)
        self.assertIsNone(self.app.task)

    def test_storage_error_happens_after_done_and_blocks_next_cycle(self):
        self.app.offline_image[20:80, 25:75] = 220
        def fail(*args):
            raise OSError("test disk full")
        self.app.store_record = fail
        self.app.pulse()
        self.pump(lambda: self.app.plc.done)
        self.assertTrue(self.app.plc.result)
        self.pump(lambda: self.app.storage_fault is not None)
        self.assertFalse(self.app.enabled)
        sequence = self.app.plc.sequence
        self.app.trigger(False)
        self.app.acknowledge()
        self.pump(lambda: self.app.plc.ready)
        self.app.pulse()
        self.assertEqual(self.app.plc.sequence, sequence)

    def test_done_does_not_wait_for_slow_storage(self):
        original = self.app.store_record
        release = __import__("threading").Event()
        def slow_store(*args):
            release.wait(2)
            return original(*args)
        self.app.store_record = slow_store
        started = time.monotonic()
        self.app.pulse()
        self.pump(lambda: self.app.plc.done)
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertEqual(self.app.storage_pending, 1)
        self.assertFalse((main.DATA / "records.jsonl").exists())
        release.set()
        self.pump(lambda: self.app.storage_pending == 0)
        self.assertTrue((main.DATA / "records.jsonl").exists())

    def test_close_waits_for_pending_storage(self):
        self.app.offline_image[20:80, 25:75] = 220
        original = self.app.store_record
        release = __import__("threading").Event()
        def slow_store(*args):
            release.wait(2)
            return original(*args)
        self.app.store_record = slow_store
        self.app.pulse()
        self.pump(lambda: self.app.plc.done)
        self.app.close()
        self.assertFalse(self.app.closed)
        release.set()
        self.pump(lambda: self.app.closed)

    def test_display_error_does_not_block_done(self):
        self.app.offline_image[20:80, 25:75] = 220
        self.app.original.show = lambda image: (_ for _ in ()).throw(
            RuntimeError("test display error"))
        self.app.pulse()
        self.pump(lambda: self.app.plc.done)
        self.assertTrue(self.app.plc.result)
        self.assertEqual(self.app.result_text.get(), "--")
        self.assertEqual(self.app.status_text.get(), "检测完成，界面显示异常")

    def test_manual_ack_cancels_pending_automatic_ack(self):
        self.app.auto_ack.set(True)
        self.app.pulse()
        self.pump(lambda: self.app.plc.done and not self.app.plc.trigger)
        self.assertIsNotNone(self.app.ack_timer)
        self.app.acknowledge()
        self.assertIsNone(self.app.ack_timer)
        self.pump(lambda: self.app.plc.ready)
        self.app.auto_ack.set(False)
        self.app.pulse()
        self.pump(lambda: self.app.plc.done)
        start = time.monotonic()
        self.pump(lambda: time.monotonic() - start > 0.5)
        self.assertTrue(self.app.plc.done)

    def test_text_setup_preview_and_handshake(self):
        image = np.full((240, 360), 220, np.uint8)
        for y in range(35, 220, 28):
            cv2.putText(image, "MANUAL ABC 123", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, 30, 1)
        self.app.offline_image = image
        self.app.config = DetectionConfig(method="text", min_ratio=0.01, max_ratio=0.4)
        self.app.trigger(True)
        self.assertEqual(self.app.plc.sequence, 0)
        self.assertFalse(self.app.plc.busy)
        self.app.preview()
        self.pump(lambda: self.app.task is None)
        self.assertIsNotNone(self.app.image)
        self.assertFalse(self.app.plc.done)
        self.assertEqual(self.app.records, [])
        self.app.set_roi((0, 0, 360, 240))
        self.app.pulse()
        self.pump(lambda: self.app.plc.done)
        self.assertTrue(self.app.plc.result)
        self.assertEqual(self.app.result_text.get(), "GO")
        self.assertEqual(self.app.records[-1]["config"]["method"], "text")

    def test_simulated_barcode_updates_screen_and_record_identifier(self):
        self.app.set_order_number("ORDER-20261019-001")
        self.assertEqual(self.app.order_text.get(), "订单号：ORDER-20261019-001")
        self.assertEqual(self.app.product, "ORDER-20261019-001")
        self.assertNotIn("order_no", self.app.settings_dict())

    def test_barcode_selects_matching_recipe_and_persists_it(self):
        recipe = self.app.recipe_store.save({
            "name": "产品A",
            **self.app.recipe_settings_dict(),
            "barcode_prefixes": ["A-"],
        })
        self.app.set_order_number("A-10001")
        self.assertEqual(self.app.active_recipe_id, recipe["id"])
        self.assertEqual(self.app.active_recipe_name, "产品A")
        self.assertEqual(self.app.recipe_store.get_active_id(), recipe["id"])
        self.assertIsNone(self.app.barcode_recipe_error)

    def test_unmatched_configured_barcode_blocks_inspection(self):
        recipe = self.app.recipe_store.get(self.app.active_recipe_id)
        recipe["barcode_prefixes"] = ["A-"]
        self.app.recipe_store.save(recipe)
        self.app.set_order_number("B-10001")
        self.assertIsNotNone(self.app.barcode_recipe_error)
        self.app.pulse()
        self.assertEqual(self.app.plc.sequence, 0)

    def test_configured_barcode_mapping_requires_scan(self):
        recipe = self.app.recipe_store.get(self.app.active_recipe_id)
        recipe["barcode_prefixes"] = ["A-"]
        self.app.recipe_store.save(recipe)
        self.app.set_order_number("")
        self.assertIsNotNone(self.app.barcode_recipe_error)
        self.app.pulse()
        self.assertEqual(self.app.plc.sequence, 0)


if __name__ == "__main__":
    unittest.main()
