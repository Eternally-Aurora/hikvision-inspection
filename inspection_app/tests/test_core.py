import ctypes
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detector import DetectionConfig, inspect
from hik_camera import HikCamera
from plc import SimulatedPLC


class DetectionTests(unittest.TestCase):
    def test_box_geometry_handles_odd_contour_point_count(self):
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        points = np.array(((80, 65), (240, 65), (240, 190), (80, 190)), dtype=np.int32)
        cv2.fillPoly(image, [points], (220, 220, 220))
        cv2.circle(image, (160, 120), 30, (0, 0, 0), -1)
        config = DetectionConfig(
            threshold=100, min_ratio=0.01, max_ratio=0.9,
            roi=(0, 0, 320, 240),
            box_corners=((40, 40), (280, 40), (280, 210), (40, 210)),
        )
        result = inspect(image, config)
        self.assertIsNotNone(result.paper_contour)
        self.assertIsNotNone(result.paper_angle)

    def test_box_geometry_accepts_flat_paper(self):
        image = np.full((240, 320), 30, dtype=np.uint8)
        image[80:180, 90:230] = 220
        config = DetectionConfig(
            threshold=150, min_ratio=0.1, max_ratio=0.8,
            roi=(0, 0, 320, 240), box_corners=((40, 40), (280, 40),
                                                (280, 210), (40, 210)),
            max_tilt_degrees=15, position_tolerance_px=2)
        result = inspect(image, config)
        self.assertTrue(result.geometry_ok)
        self.assertTrue(result.go)
        self.assertLessEqual(result.paper_angle, 15)

    def test_box_geometry_rejects_paper_outside_boundary(self):
        image = np.full((240, 320), 30, dtype=np.uint8)
        image[80:180, 230:319] = 220
        config = DetectionConfig(
            threshold=150, min_ratio=0.1, max_ratio=0.8,
            roi=(0, 0, 320, 240), box_corners=((40, 40), (280, 40),
                                                (280, 210), (40, 210)),
            max_tilt_degrees=15, position_tolerance_px=2)
        result = inspect(image, config)
        self.assertFalse(result.geometry_ok)
        self.assertFalse(result.go)

    def test_present_absent_and_background_rejection(self):
        config = DetectionConfig(threshold=150, min_ratio=0.1, max_ratio=0.6)
        paper = np.full((100, 100), 30, dtype=np.uint8)
        paper[20:80, 25:75] = 220
        before = paper.copy()
        self.assertTrue(inspect(paper, config).go)
        self.assertFalse(inspect(np.full_like(paper, 30), config).go)
        self.assertFalse(inspect(np.full_like(paper, 220), config).go)
        np.testing.assert_array_equal(paper, before)

    def test_noise_does_not_accumulate_into_one_paper(self):
        image = np.zeros((100, 100), np.uint8)
        for x in range(0, 100, 10):
            for y in range(0, 100, 10):
                image[y:y + 4, x:x + 4] = 255
        config = DetectionConfig(threshold=100, min_ratio=0.08, max_ratio=0.8)
        self.assertFalse(inspect(image, config).go)

    def test_roi_rejects_paper_outside_box(self):
        image = np.zeros((100, 100, 3), np.uint8)
        image[0:50, 0:50] = 255
        config = DetectionConfig(roi=(60, 60, 40, 40))
        self.assertFalse(inspect(image, config).go)
        with self.assertRaises(ValueError):
            inspect(image, DetectionConfig(roi=(80, 80, 30, 30)))

    def test_dark_target(self):
        image = np.full((100, 100), 230, np.uint8)
        image[20:80, 25:75] = 20
        self.assertTrue(inspect(image, DetectionConfig(
            threshold=100, polarity="dark", min_ratio=0.1, max_ratio=0.6)).go)

    def test_invalid_parameters(self):
        for config in (
            DetectionConfig(threshold=256), DetectionConfig(threshold=120.5),
            DetectionConfig(min_ratio=0.8, max_ratio=0.2),
            DetectionConfig(roi=(1, 2, 3)), DetectionConfig(roi=(-1, 0, 5, 5)),
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                config.validate()

class TextDetectionTests(unittest.TestCase):
    def setUp(self):
        self.config = DetectionConfig(
            method="text", roi=(0, 0, 360, 240), min_ratio=0.01, max_ratio=0.4)

    def printed_image(self):
        image = np.full((240, 360), 220, dtype=np.uint8)
        for y in range(35, 220, 28):
            cv2.putText(image, "INSTRUCTION ABC 123", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, 40, 1, cv2.LINE_AA)
        return image

    def test_text_is_detected_under_different_brightness(self):
        image = self.printed_image()
        for factor in (0.35, 0.6, 1.0):
            with self.subTest(factor=factor):
                result = inspect((image * factor).astype(np.uint8), self.config)
                self.assertTrue(result.go)
                self.assertGreaterEqual(result.components, self.config.min_components)
        np.testing.assert_array_equal(image, self.printed_image())

    def test_blank_shadow_and_noise_are_not_text(self):
        blank = np.full((240, 360), 220, np.uint8)
        shadow = blank.copy()
        shadow[60:180, 70:290] = 40
        gradient = np.tile(np.linspace(30, 200, 360).astype(np.uint8), (240, 1))
        noise = np.clip(blank.astype(np.int16) + np.random.default_rng(0).integers(
            -2, 3, blank.shape), 0, 255).astype(np.uint8)
        for image in (blank, shadow, gradient, noise):
            with self.subTest(mean=float(image.mean())):
                self.assertFalse(inspect(image, self.config).go)

    def test_text_outside_roi_is_ignored(self):
        image = self.printed_image()
        config = DetectionConfig(method="text", roi=(0, 0, 360, 15))
        with self.assertRaises(ValueError):
            inspect(image, config)
        bigger = np.full((480, 360), 220, np.uint8)
        bigger[240:] = image
        self.assertFalse(inspect(bigger, self.config).go)

    def test_text_requires_roi_and_valid_parameters(self):
        with self.assertRaises(ValueError):
            inspect(self.printed_image(), DetectionConfig(method="text"))
        for config in (DetectionConfig(text_block=30), DetectionConfig(text_offset=0),
                       DetectionConfig(min_components=0), DetectionConfig(method="unknown")):
            with self.subTest(config=config), self.assertRaises(ValueError):
                config.validate()


class PLCTests(unittest.TestCase):
    def setUp(self):
        self.plc = SimulatedPLC(connected=True)

    def test_only_rising_edges_and_full_handshake(self):
        job = self.plc.set_trigger(True)
        self.assertEqual(job, 1)
        self.assertTrue(self.plc.busy)
        self.assertIsNone(self.plc.set_trigger(True))
        self.assertTrue(self.plc.complete(job, False))
        self.assertFalse(self.plc.result)
        self.assertTrue(self.plc.done)
        self.assertFalse(self.plc.ready)
        self.assertTrue(self.plc.acknowledge())
        self.plc.release_ack()
        self.assertFalse(self.plc.ready)  # Trigger is still high.
        self.assertIsNone(self.plc.set_trigger(True))
        self.plc.set_trigger(False)
        self.assertTrue(self.plc.ready)
        self.assertEqual(self.plc.set_trigger(True), 2)

    def test_busy_retrigger_is_not_queued(self):
        job = self.plc.set_trigger(True)
        self.plc.set_trigger(False)
        self.assertIsNone(self.plc.set_trigger(True))
        self.plc.set_trigger(False)
        self.assertEqual(self.plc.sequence, 1)
        self.plc.complete(job, True)
        self.plc.acknowledge()
        self.plc.release_ack()
        self.assertEqual(self.plc.sequence, 1)

    def test_fault_and_stale_result_never_raise_done(self):
        job = self.plc.set_trigger(True)
        self.plc.set_trigger(False)
        self.plc.fail(job)
        self.assertTrue(self.plc.fault)
        self.assertFalse(self.plc.done)
        self.assertIsNone(self.plc.result)
        self.assertFalse(self.plc.complete(job, True))
        self.assertFalse(self.plc.ready)
        self.plc.reset()
        self.assertTrue(self.plc.ready)
        next_job = self.plc.set_trigger(True)
        self.assertFalse(self.plc.complete(job, True))
        self.assertTrue(self.plc.complete(next_job, True))


class CameraSdkCompatibilityTests(unittest.TestCase):
    @staticmethod
    def sdk(camera_class):
        return SimpleNamespace(
            MvCamera=camera_class,
            MV_CC_DEVICE_INFO_LIST=lambda: SimpleNamespace(nDeviceNum=0),
            MV_GIGE_DEVICE=1,
            MV_USB_DEVICE=4,
        )

    def test_old_sdk_without_initialize_or_finalize_is_supported(self):
        calls = []

        class OldCamera:
            @staticmethod
            def MV_CC_EnumDevices(types, devices):
                calls.append(("enum", types))
                devices.nDeviceNum = 0
                return 0

        camera = HikCamera()
        camera.sdk = self.sdk(OldCamera)
        self.assertEqual(camera.enumerate(), [])
        camera.close()
        self.assertEqual(calls, [("enum", 5)])
        self.assertFalse(camera.initialized)

    def test_new_sdk_initializes_and_finalizes_once(self):
        calls = []

        class NewCamera:
            @staticmethod
            def MV_CC_Initialize():
                calls.append("initialize")
                return 0

            @staticmethod
            def MV_CC_EnumDevices(types, devices):
                calls.append("enum")
                devices.nDeviceNum = 0
                return 0

            @staticmethod
            def MV_CC_Finalize():
                calls.append("finalize")
                return 0

        camera = HikCamera()
        camera.sdk = self.sdk(NewCamera)
        camera.enumerate()
        camera.enumerate()
        camera.close()
        self.assertEqual(calls, ["initialize", "enum", "enum", "finalize"])


class CameraPacketSizeTests(unittest.TestCase):
    def configure(self, current_size, optimal_size, set_failures=()):
        calls = []

        class FakeCamera:
            def MV_CC_GetOptimalPacketSize(self):
                return optimal_size

            def MV_CC_GetIntValue(self, key, output):
                output.value = current_size
                return 0

            def MV_CC_SetIntValue(self, key, value):
                calls.append((key, value))
                return 1 if value in set_failures else 0

        camera = HikCamera()
        camera.camera = FakeCamera()
        optimizations, warnings = [], []
        camera._configure_packet_size(optimizations, warnings)
        return calls, optimizations, warnings

    def test_keeps_packet_size_when_it_matches_sdk_optimum(self):
        calls, optimizations, warnings = self.configure(1500, 1500)
        self.assertEqual(calls, [])
        self.assertEqual(optimizations, ["包大小 1500"])
        self.assertEqual(warnings, [])

    def test_falls_back_to_standard_mtu_when_probe_fails(self):
        calls, optimizations, warnings = self.configure(9000, 0)
        self.assertEqual(calls, [("GevSCPSPacketSize", 1500)])
        self.assertEqual(optimizations, ["包大小 9000→1500"])
        self.assertEqual(warnings, [])

    def test_falls_back_to_standard_mtu_if_optimum_cannot_be_set(self):
        calls, optimizations, warnings = self.configure(
            1500, 8192, set_failures=(8192,))
        self.assertEqual(calls, [("GevSCPSPacketSize", 8192)])
        self.assertEqual(optimizations, ["包大小 1500"])
        self.assertEqual(warnings, [])


class CameraBufferTests(unittest.TestCase):
    def camera(self, failure=None):
        array = (ctypes.c_ubyte * 12)(*range(12))
        info = SimpleNamespace(
            nLostPacket=1 if failure == "lost" else 0, nFrameNum=9,
            nExtendWidth=0, nWidth=4, nExtendHeight=0, nHeight=3,
            nFrameLenEx=12, nFrameLen=12, enPixelType=17301505)
        frame = SimpleNamespace(pBufAddr=ctypes.cast(array, ctypes.POINTER(ctypes.c_ubyte)),
                                stFrameInfo=info)
        calls = []
        class Fake:
            def MV_CC_ClearImageBuffer(self):
                calls.append("clear")
                return 0

            def MV_CC_SetCommandValue(self, command):
                calls.append("trigger")
                return 0

            def MV_CC_GetImageBuffer(self, out, timeout):
                calls.append("get")
                return 0x80000007 if failure == "timeout" else 0

            def MV_CC_FreeImageBuffer(self, out):
                calls.append("free")
                for i in range(12):
                    array[i] = 255
                return 0
        camera = HikCamera()
        camera.sdk = SimpleNamespace(MV_FRAME_OUT=lambda: frame, PixelType_Gvsp_Mono8=17301505)
        camera.camera, camera.grabbing = Fake(), True
        return camera, calls

    def test_buffer_is_copied_before_sdk_release(self):
        camera, calls = self.camera()
        image, number = camera.capture()
        self.assertEqual(number, 9)
        np.testing.assert_array_equal(image, np.arange(12, dtype=np.uint8).reshape(3, 4))
        self.assertEqual(calls, ["clear", "trigger", "get", "free"])

    def test_legacy_frame_info_without_extended_fields_is_supported(self):
        camera, calls = self.camera()
        info = camera.sdk.MV_FRAME_OUT().stFrameInfo
        del info.nExtendWidth
        del info.nExtendHeight
        del info.nFrameLenEx
        image, number = camera.capture()
        self.assertEqual(image.shape, (3, 4))
        self.assertEqual(number, 9)
        self.assertEqual(calls, ["clear", "trigger", "get", "free"])

    def test_invalid_frame_is_freed_but_timeout_is_not(self):
        for failure, expected in (("lost", ["clear", "trigger", "get", "free"]),
                                  ("timeout", ["clear", "trigger", "get"])):
            camera, calls = self.camera(failure)
            with self.subTest(failure=failure), self.assertRaises(RuntimeError):
                camera.capture()
            self.assertEqual(calls, expected)


if __name__ == "__main__":
    unittest.main()
