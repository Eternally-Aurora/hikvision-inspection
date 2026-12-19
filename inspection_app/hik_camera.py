import ctypes
import importlib
import logging
import os
from pathlib import Path
import struct
import sys

import numpy as np


LOGGER = logging.getLogger("inspection")
_DLL_HANDLES = []


def load_sdk():
    if os.name != "nt":
        raise RuntimeError("当前适配器使用 Windows MVS SDK")
    frozen = getattr(sys, "frozen", False)
    project = (Path(sys.executable).resolve().parent if frozen
               else Path(__file__).resolve().parents[1])
    bundle = Path(getattr(sys, "_MEIPASS", project))
    candidates = [
        project / "MVS" / "Development" / "Samples" / "Python" / "MvImport",
        bundle / "MvImport",
        bundle,
    ]
    env_root = os.environ.get("MVCAM_COMMON_RUNENV")
    if env_root:
        candidates.append(Path(env_root) / "Samples" / "Python" / "MvImport")
    module_dir = next((p for p in candidates if (p / "MvCameraControl_class.py").is_file()), None)
    if module_dir is None and not frozen:
        raise RuntimeError("找不到 MVS Python 接口，请保留项目旁的 MVS 目录")
    if module_dir is not None and str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    arch = "Win64_x64" if struct.calcsize("P") == 8 else "Win32_i86"
    runtime_dirs = []
    for name in ("CommonProgramFiles(x86)", "CommonProgramFiles"):
        if os.environ.get(name):
            runtime_dirs.append(Path(os.environ[name]) / "MVS" / "Runtime" / arch)
    if env_root:
        runtime_dirs.append(Path(env_root) / "Runtime" / arch)
    # The vendor wrapper loads by DLL name with winmode=0, so pre-load its
    # absolute path and keep the dependency directory alive for the session.
    for directory in runtime_dirs:
        dll = directory / "MvCameraControl.dll"
        if dll.is_file():
            if hasattr(os, "add_dll_directory"):
                _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
            _DLL_HANDLES.append(ctypes.WinDLL(str(dll), winmode=0x1100))
            break
    try:
        return importlib.import_module("MvCameraControl_class")
    except (OSError, ImportError) as exc:
        raise RuntimeError("MVS 运行库加载失败，请检查 SDK 与 Python 位数是否一致") from exc


def check(code, action):
    if code:
        raise RuntimeError(f"{action}失败，MVS 错误码 0x{code & 0xFFFFFFFF:08X}")


def decode(chars):
    raw = bytes(chars).split(b"\0", 1)[0]
    return raw.decode("utf-8", errors="replace")


class HikCamera:
    def __init__(self):
        self.sdk = None
        self.camera = None
        self.initialized = self.created = self.opened = self.grabbing = False
        self.devices = []
        self.device_list = None
        self.restore = []
        self.trigger_command = "TriggerSoftware"
        self.last_frame = None
        self.selector = None

    def enumerate(self):
        if self.sdk is None:
            self.sdk = load_sdk()
        if not self.initialized:
            initialize = getattr(self.sdk.MvCamera, "MV_CC_Initialize", None)
            if initialize is not None:
                check(initialize(), "初始化 SDK")
            self.initialized = True
        self.device_list = self.sdk.MV_CC_DEVICE_INFO_LIST()
        check(self.sdk.MvCamera.MV_CC_EnumDevices(
            self.sdk.MV_GIGE_DEVICE | self.sdk.MV_USB_DEVICE, self.device_list), "枚举相机")
        self.devices = []
        for index in range(self.device_list.nDeviceNum):
            info = self.device_list.pDeviceInfo[index].contents
            if info.nTLayerType == self.sdk.MV_GIGE_DEVICE:
                detail = info.SpecialInfo.stGigEInfo
                ip = ".".join(str((detail.nCurrentIp >> shift) & 255) for shift in (24, 16, 8, 0))
            else:
                detail = info.SpecialInfo.stUsb3VInfo
                ip = "USB3"
            self.devices.append({
                "index": index, "model": decode(detail.chModelName),
                "serial": decode(detail.chSerialNumber), "address": ip,
            })
        return self.devices

    def _set_enum(self, key, value):
        previous = self.sdk.MVCC_ENUMVALUE()
        check(self.camera.MV_CC_GetEnumValue(key, previous), f"读取 {key}")
        check(self.camera.MV_CC_SetEnumValueByString(key, value), f"设置 {key}={value}")
        self.restore.append(("enum", key, previous.nCurValue))

    def _set_bool(self, key, value):
        previous = ctypes.c_bool()
        check(self.camera.MV_CC_GetBoolValue(key, previous), f"读取 {key}")
        check(self.camera.MV_CC_SetBoolValue(key, value), f"设置 {key}")
        self.restore.append(("bool", key, previous.value))

    def _configure_packet_size(self, optimizations, warnings):
        get_optimal = getattr(self.camera, "MV_CC_GetOptimalPacketSize", None)
        optimal = int(get_optimal()) if get_optimal is not None else 0
        candidates = [optimal] if 576 <= optimal <= 65535 else []
        if 1500 not in candidates:
            candidates.append(1500)

        current = ctypes.c_int()
        has_current = self.camera.MV_CC_GetIntValue(
            "GevSCPSPacketSize", current) == 0
        if has_current and current.value == optimal and optimal in candidates:
            optimizations.append(f"包大小 {current.value}")
            LOGGER.info("相机包大小使用当前链路配置: %s", current.value)
            return

        for target in candidates:
            if has_current and current.value == target:
                optimizations.append(f"包大小 {current.value}")
                return
            if self.camera.MV_CC_SetIntValue("GevSCPSPacketSize", target) == 0:
                label = (f"{current.value}→{target}" if has_current else str(target))
                optimizations.append(f"包大小 {label}")
                LOGGER.info("相机包大小设置为 %s", target)
                return
        warnings.append("无法设置 GigE 包大小，请在 MVS 中将相机包大小设为 1500 后重试")

    def open(self, index):
        if self.camera is not None:
            raise RuntimeError("相机已经连接")
        if self.device_list is None or not 0 <= index < self.device_list.nDeviceNum:
            raise RuntimeError("请先枚举并选择相机")
        try:
            info = self.device_list.pDeviceInfo[index].contents
            self.camera = self.sdk.MvCamera()
            check(self.camera.MV_CC_CreateHandle(info), "创建相机句柄")
            self.created = True
            code = self.camera.MV_CC_OpenDevice(self.sdk.MV_ACCESS_Exclusive, 0)
            if code:
                raise RuntimeError(
                    f"打开相机失败 0x{code & 0xFFFFFFFF:08X}；请先在 MVS 中断开该设备，"
                    "并检查网卡 IP 和相机 IP")
            self.opened = True

            # 🔥 极限优化：自动设置所有网络参数
            optimizations = []
            warnings = []
            try:
                self._configure_packet_size(optimizations, warnings)

                # Keep the configured packet delay; clearing it can increase bursts.
                exposure = ctypes.c_float()
                if self.camera.MV_CC_GetFloatValue("ExposureTime", exposure) == 0:
                    current_exp = exposure.value
                    LOGGER.info(f"📸 当前曝光: {current_exp:.0f}μs")
                    if current_exp > 3000:  # 大于3ms就优化到2ms
                        target_exp = 2000.0
                        if self.camera.MV_CC_SetFloatValue("ExposureTime", target_exp) == 0:
                            optimizations.append(f"曝光 {current_exp:.0f}→{target_exp:.0f}μs")
                        else:
                            warnings.append(f"⚠️ 曝光时间 {current_exp:.0f}μs 较长，建议在MVS中改为2000μs")

                # 4. 关闭触发延时
                trigger_delay = ctypes.c_float()
                if self.camera.MV_CC_GetFloatValue("TriggerDelay", trigger_delay) == 0:
                    if trigger_delay.value > 0:
                        if self.camera.MV_CC_SetFloatValue("TriggerDelay", 0) == 0:
                            optimizations.append(f"触发延时 {trigger_delay.value:.0f}→0")

                if optimizations:
                    LOGGER.info(f"✅ 相机优化: {', '.join(optimizations)}")
                else:
                    LOGGER.info("📌 相机参数已是最优配置")

                if warnings:
                    for warning in warnings:
                        LOGGER.warning(warning)

            except Exception as exc:
                LOGGER.warning(f"⚠️ 网络参数优化失败：{exc}")

            access = self.sdk.MV_XML_AccessMode()
            readable = (self.camera.MV_XML_GetNodeAccessMode("FrameTriggerControl", access) == 0
                        and access.value in (self.sdk.AM_RO, self.sdk.AM_RW))
            if readable:
                self._set_bool("FrameTriggerMode", False)
                self._set_enum("FrameTriggerSource", "Software")
                self._set_bool("FrameTriggerMode", True)
                self.trigger_command = "FrameTriggerSoftware"
                self.selector = "FrameTriggerMode"
            else:
                selected = self.sdk.MVCC_ENUMVALUE()
                check(self.camera.MV_CC_GetEnumValue("TriggerSelector", selected),
                      "读取 TriggerSelector")
                original = selected.nCurValue
                entry = self.sdk.MVCC_ENUMENTRY()
                entry.nValue = original
                preferred = ""
                if self.camera.MV_CC_GetEnumEntrySymbolic("TriggerSelector", entry) == 0:
                    preferred = decode(entry.chSymbolic)
                # Both area-scan and line-scan frame triggers are tried.
                selectors = ["FrameStart", "FrameBurstStart"]
                if preferred in selectors:
                    selectors.remove(preferred)
                    selectors.insert(0, preferred)
                for selector in selectors:
                    if self.camera.MV_CC_SetEnumValueByString("TriggerSelector", selector) == 0:
                        self.restore.append(("enum", "TriggerSelector", original))
                        self.selector = selector
                        break
                else:
                    raise RuntimeError("相机不支持 FrameStart / FrameBurstStart 软件帧触发")
                self._set_enum("TriggerMode", "Off")
                self._set_enum("TriggerSource", "Software")
                self._set_enum("TriggerMode", "On")
            check(self.camera.MV_CC_StartGrabbing(), "开始等待触发")
            self.grabbing = True
            return f"{self.devices[index]['model']} | {self.devices[index]['address']} | {self.selector}"
        except Exception:
            self.close()
            raise

    def capture(self, timeout_ms=3000):
        if not self.grabbing:
            raise RuntimeError("相机尚未连接")
        check(self.camera.MV_CC_ClearImageBuffer(), "清空旧帧")
        check(self.camera.MV_CC_SetCommandValue(self.trigger_command), "软件触发")
        frame = self.sdk.MV_FRAME_OUT()
        code = self.camera.MV_CC_GetImageBuffer(frame, timeout_ms)
        if code:
            raise RuntimeError(
                f"采图超时或失败 0x{code & 0xFFFFFFFF:08X}；"
                "线阵相机还需确认行触发、编码器和帧高设置")
        try:
            if not frame.pBufAddr:
                raise RuntimeError("相机返回空图像")
            info = frame.stFrameInfo
            if info.nLostPacket:
                raise RuntimeError(f"本帧丢包 {info.nLostPacket}，不进行正常判定")
            if self.last_frame == info.nFrameNum:
                raise RuntimeError("收到重复帧号，请重新连接相机")
            width = getattr(info, "nExtendWidth", 0) or info.nWidth
            height = getattr(info, "nExtendHeight", 0) or info.nHeight
            length = getattr(info, "nFrameLenEx", 0) or info.nFrameLen
            if width <= 0 or height <= 0 or length <= 0:
                raise RuntimeError("无效的图像尺寸或长度")
            if info.enPixelType == self.sdk.PixelType_Gvsp_Mono8:
                if length < width * height:
                    raise RuntimeError("Mono8 图像数据不完整")
                image = np.ctypeslib.as_array(frame.pBufAddr, shape=(width * height,)).copy()
                image = image.reshape(height, width)
            else:
                # Packed Mono10/12 and Bayer are converted by the SDK, not reshaped as Mono8.
                if info.enPixelType & 0x80000000:
                    raise RuntimeError("当前不支持 HB 压缩图像，请在 MVS 中切换为未压缩像素格式")
                buffer = (ctypes.c_ubyte * (width * height * 3))()
                conversion = self.sdk.MV_CC_PIXEL_CONVERT_PARAM_EX()
                conversion.nWidth, conversion.nHeight = width, height
                conversion.pSrcData, conversion.nSrcDataLen = frame.pBufAddr, length
                conversion.enSrcPixelType = info.enPixelType
                conversion.enDstPixelType = self.sdk.PixelType_Gvsp_BGR8_Packed
                conversion.pDstBuffer = buffer
                conversion.nDstBufferSize = len(buffer)
                check(self.camera.MV_CC_ConvertPixelTypeEx(conversion), "转换像素格式")
                if conversion.nDstLen != len(buffer):
                    raise RuntimeError("像素转换返回的图像长度异常")
                image = np.ctypeslib.as_array(buffer).reshape(height, width, 3).copy()
            self.last_frame = int(info.nFrameNum)
            return image, self.last_frame
        finally:
            check(self.camera.MV_CC_FreeImageBuffer(frame), "释放图像缓存")

    def close(self):
        issues = []
        if self.camera is not None:
            if self.grabbing:
                code = self.camera.MV_CC_StopGrabbing()
                if code:
                    issues.append(f"停止采集: 0x{code:08X}")
                self.grabbing = False
            if self.opened:
                for kind, key, value in reversed(self.restore):
                    setter = (self.camera.MV_CC_SetEnumValue if kind == "enum"
                              else self.camera.MV_CC_SetBoolValue)
                    code = setter(key, value)
                    if code:
                        issues.append(f"恢复 {key}: 0x{code:08X}")
                self.restore.clear()
                code = self.camera.MV_CC_CloseDevice()
                if code:
                    issues.append(f"关闭相机: 0x{code:08X}")
            if self.created:
                self.camera.MV_CC_DestroyHandle()
        self.camera = None
        self.created = self.opened = False
        self.last_frame = None
        if self.initialized:
            finalize = getattr(self.sdk.MvCamera, "MV_CC_Finalize", None)
            if finalize is not None:
                finalize()
            self.initialized = False
        self.device_list = None
        if issues:
            LOGGER.warning("相机清理警告：%s", "；".join(issues))
