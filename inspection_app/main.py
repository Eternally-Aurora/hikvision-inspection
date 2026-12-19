import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
from datetime import datetime
import json
import logging
from pathlib import Path
import queue
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from detector import DetectionConfig, inspect
from hik_camera import HikCamera
from plc import SimulatedPLC
from plc_tcp import SiemensTcpServer
from recipe_store import RecipeStore
from monthly_reports import (
    export_monthly_workbooks,
    purge_expired_images,
    save_detection_images,
)


BASE = (Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False) else Path(__file__).resolve().parent)
DATA = BASE / "data"
LOGGER = logging.getLogger("inspection")


class ImagePane(tk.Canvas):
    def __init__(self, master, on_roi=None, on_box_corners=None):
        super().__init__(master, bg="#17191c", highlightthickness=0, width=400, height=300)
        self.image = None
        self.photo = None
        self.geometry_map = None
        self.on_roi = on_roi
        self.on_box_corners = on_box_corners
        self.box_calibration_active = False
        self.calibration_points = []
        self.start = None
        self.box = None
        self.bind("<Configure>", lambda event: self.redraw())
        if on_roi:
            self.bind("<ButtonPress-1>", self.press)
            self.bind("<B1-Motion>", self.drag)
            self.bind("<ButtonRelease-1>", self.release)

    def show(self, image):
        self.image = image
        self.redraw()

    def redraw(self):
        self.delete("all")
        self.geometry_map = None
        if self.image is None:
            return
        height, width = self.image.shape[:2]
        available_w, available_h = max(1, self.winfo_width()), max(1, self.winfo_height())
        scale = min(available_w / width, available_h / height)
        display_w, display_h = max(1, round(width * scale)), max(1, round(height * scale))
        offset_x, offset_y = (available_w - display_w) // 2, (available_h - display_h) // 2
        rgb = self.image if self.image.ndim == 2 else cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        picture = Image.fromarray(rgb).resize((display_w, display_h), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(picture)
        self.create_image(offset_x, offset_y, anchor="nw", image=self.photo)
        self.geometry_map = (offset_x, offset_y, display_w / width, display_h / height)
        if self.calibration_points:
            points = []
            for index, (point_x, point_y) in enumerate(self.calibration_points, 1):
                canvas_x = offset_x + point_x * self.geometry_map[2]
                canvas_y = offset_y + point_y * self.geometry_map[3]
                points.append((canvas_x, canvas_y))
                self.create_oval(canvas_x - 5, canvas_y - 5, canvas_x + 5, canvas_y + 5,
                                 fill="#ffcc00", outline="white", width=2)
                self.create_text(canvas_x + 12, canvas_y - 12, text=str(index),
                                 fill="white", font=("Arial", 12, "bold"))
            if len(points) > 1:
                self.create_line(
                    *[coordinate for point in points for coordinate in point],
                    fill="#ffcc00", width=2)

    def point(self, event):
        if self.geometry_map is None:
            return None
        x, y, sx, sy = self.geometry_map
        height, width = self.image.shape[:2]
        return (min(width - 1, max(0, round((event.x - x) / sx))),
                min(height - 1, max(0, round((event.y - y) / sy))))

    def press(self, event):
        if self.box_calibration_active:
            point = self.point(event)
            if point is None:
                return
            self.calibration_points.append(point)
            if len(self.calibration_points) == 4:
                points = tuple(self.calibration_points)
                self.calibration_points = []
                self.box_calibration_active = False
                self.on_box_corners(points)
            else:
                self.redraw()
            return
        self.start = self.point(event)

    def drag(self, event):
        if self.box_calibration_active:
            return
        end = self.point(event)
        if self.start is None or end is None:
            return
        x, y, sx, sy = self.geometry_map
        if self.box:
            self.delete(self.box)
        self.box = self.create_rectangle(
            x + self.start[0] * sx, y + self.start[1] * sy,
            x + end[0] * sx, y + end[1] * sy, outline="#36c9f0", width=2)

    def release(self, event):
        if self.box_calibration_active:
            return
        end = self.point(event)
        if self.start is not None and end is not None:
            x, y = min(self.start[0], end[0]), min(self.start[1], end[1])
            w, h = abs(end[0] - self.start[0]), abs(end[1] - self.start[1])
            if w >= 4 and h >= 4:
                self.on_roi((x, y, w, h))
        self.start = None
        self.redraw()

    def begin_box_calibration(self):
        self.box_calibration_active = True
        self.calibration_points = []
        self.redraw()


class InspectionApp:
    def __init__(self, root, auto_connect=True, auto_listen=False):
        self.root = root
        self.root.title("视觉检测 - 订单号")
        self.root.geometry("1440x900")
        self.root.minsize(1000, 700)
        self.root.configure(bg="#f0f2f5")
        self.root.option_add("*Font", ("Microsoft YaHei UI", 10))
        DATA.mkdir(exist_ok=True)
        (DATA / "logs").mkdir(exist_ok=True)
        self.recipe_store = RecipeStore(DATA / "recipes")
        self.active_recipe_id = None
        self.active_recipe_name = "未选择"
        self.barcode_recipe_error = None
        LOGGER.setLevel(logging.INFO)
        handler = logging.FileHandler(
            DATA / "logs" / f"{datetime.now():%Y-%m-%d}.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOGGER.addHandler(handler)
        self.log_handler = handler
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inspection")
        self.storage_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="storage")
        self.storage_pending = 0
        self.storage_limit = 8
        self.storage_fault = None
        self.retention_running = False
        self.events = queue.Queue()
        self.camera = HikCamera()
        self.plc = SimulatedPLC()
        self.selected_device = None
        # 网络线程只投递事件；poll 在 Tk 主线程内处理触发和结果。
        self.tcp_plc = SiemensTcpServer(
            lambda kind, data: self.events.put(("tcp", True, (kind, data))))
        # 内部任务号与 PLC 请求编号分别保存，并绑定到接收请求的 TCP 连接。
        self.tcp_jobs = {}
        self.tcp_session = None
        self.config = DetectionConfig(
            method="text", threshold=160, polarity="dark",
            min_ratio=0.02, max_ratio=0.25,
            roi=(24, 653, 1359, 317),
            text_block=31, text_offset=8, min_components=50)
        self.timeout_ms = 500
        self.delay_s = 0.0
        self.product = ""
        self.source = "hik"
        self.tcp_port = 2000
        self.offline_image = None
        self.devices = []
        self.image = None
        self.last_record = None
        self.records = []
        self.alarms = []
        self.task = None
        self.closing = False
        self.closed = False
        self.enabled = True
        self.pulse_timer = self.ack_timer = self.release_timer = self.cycle_timer = None
        self.startup_connect_timer = None
        self.startup_connect_attempt = 0
        self.startup_tcp_timer = None
        self.auto_ack = tk.BooleanVar(value=True)
        self.auto_cycle = tk.BooleanVar(value=False)
        self.period = tk.StringVar(value="3")
        self.status_text = tk.StringVar(value="未连接")
        self.result_text = tk.StringVar(value="--")
        self.detail_text = tk.StringVar(value="面积 --   灰度 --   耗时 --")
        self.device_text = tk.StringVar(value="相机：未连接")
        self.source_text = tk.StringVar(value="海康相机 / 模拟 PLC")
        self.user_text = tk.StringVar(value="运行：免登录")
        self.order_text = tk.StringVar(value="订单号：未扫码")
        self.recipe_text = tk.StringVar(value="配方：未选择")
        self.load_hardware_settings()
        self.load_settings()
        self.build_ui()
        self.log("程序已启动，免登录运行；正在自动连接相机")
        if auto_listen:
            self.log(f"正在自动启动 PLC TCP 监听，端口 {self.tcp_port}")
        else:
            self.log("默认模拟 PLC；TCP 通信仍需点击 TCP监听手动启动")
        self.log("箱口未标定前，真实相机/TCP检测会被锁定")
        self.root.after(20, self.poll)
        if auto_connect:
            self.startup_connect_timer = self.root.after(300, self.startup_connect)
        if auto_listen:
            self.startup_tcp_timer = self.root.after(200, self.startup_tcp_listener)
        self.root.after(1000, self.start_retention_cleanup)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.update_signals()

    def build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", padding=(10, 6))
        style.configure("TCheckbutton", background="#f0f2f5")
        style.configure("TLabel", background="#f0f2f5")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=3, minsize=250)
        self.root.rowconfigure(3, weight=2, minsize=170)

        nav = tk.Frame(self.root, bg="#087fc5", height=100)
        nav.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 0))
        nav.grid_propagate(False)
        brand = tk.Frame(nav, bg="#087fc5", width=150)
        brand.pack(side="left", fill="y")
        brand.pack_propagate(False)
        tk.Label(brand, text="视觉检测", bg="#087fc5", fg="white",
                 font=("Microsoft YaHei UI", 18, "bold")).pack(pady=(17, 2))
        tk.Label(brand, textvariable=self.order_text, bg="#087fc5",
                 fg="#e9f5ff", wraplength=140).pack()
        actions = [
            ("产品设置", self.settings), ("配方管理", self.recipes),
            ("消除报警", self.reset), ("放行", self.toggle_enabled),
            ("相机参数", self.camera_settings), ("数据记录", self.history),
            ("其他", self.other),
        ]
        glyphs = ("\ue713", "\ue8f1", "\ue7ba", "\ue768",
                  "\ue722", "\ue8a5", "\ue712")
        for i, (name, command) in enumerate(actions):
            color = "#078bdb" if i % 2 == 0 else "#087fc5"
            tile = tk.Frame(nav, bg=color, cursor="hand2")
            tile.pack(side="left", fill="both", expand=True, padx=(1, 0), pady=1)
            icon = tk.Label(tile, text=glyphs[i], font=("Segoe MDL2 Assets", 19),
                            fg="white", bg=color, cursor="hand2")
            icon.pack(pady=(16, 6))
            label = tk.Label(tile, text=name, fg="white", bg=color, cursor="hand2",
                             font=("Microsoft YaHei UI", 12))
            label.pack()
            for widget in (tile, icon, label):
                widget.bind("<Button-1>", lambda event, action=command: action())

        controls = tk.Frame(self.root, bg="#f0f2f5")
        controls.grid(row=1, column=0, sticky="ew", padx=10, pady=8)
        command_row = tk.Frame(controls, bg="#f0f2f5")
        command_row.pack(side="top", fill="x")
        cycle_row = tk.Frame(controls, bg="#f0f2f5")
        cycle_row.pack(side="top", fill="x", pady=(5, 0))
        for text, command in [
            ("连接相机", self.connect), ("断开", self.disconnect),
            ("采图预览", self.preview),
            ("标定箱口四角", self.calibrate_box_corners),
            ("模拟上升沿", self.pulse), ("触发置高", lambda: self.trigger(True)),
            ("触发置低", lambda: self.trigger(False)), ("PLC 确认", self.acknowledge),
        ]:
            ttk.Button(command_row, text=text, command=command).pack(side="left", padx=(0, 5))
        ttk.Checkbutton(cycle_row, text="自动确认", variable=self.auto_ack).pack(side="left", padx=5)
        ttk.Checkbutton(cycle_row, text="周期触发", variable=self.auto_cycle,
                        command=self.schedule_cycle).pack(side="left", padx=5)
        ttk.Spinbox(cycle_row, from_=0.2, to=60, increment=0.5, textvariable=self.period,
                    width=5).pack(side="left")
        ttk.Label(cycle_row, text="秒").pack(side="left", padx=4)
        ttk.Button(cycle_row, text="TCP监听", command=self.start_tcp_listener).pack(
            side="left", padx=(16, 5))
        ttk.Button(cycle_row, text="停止TCP", command=self.stop_tcp_listener).pack(side="left")
        images = tk.Frame(self.root, bg="#c9d0d7")
        images.grid(row=2, column=0, sticky="nsew", padx=10)
        images.rowconfigure(1, weight=1)
        images.columnconfigure((0, 1), weight=1, uniform="image")
        for col, title in enumerate(("检测图像", "检测结果")):
            tk.Label(images, text=title, anchor="w", padx=9, pady=5,
                     bg="#e8edf2", fg="#253849").grid(row=0, column=col, sticky="ew", padx=1)
        self.original = ImagePane(
            images, self.set_roi, on_box_corners=self.set_box_corners)
        self.original.grid(row=1, column=0, sticky="nsew", padx=(0, 1))
        self.result_panel = tk.Frame(images, bg="#17191c", width=400, height=300)
        self.result_panel.grid(row=1, column=1, sticky="nsew")
        self.result_panel.grid_propagate(False)
        self.result_label = tk.Label(
            self.result_panel, textvariable=self.result_text,
            font=("Arial", 48, "bold"), fg="#939ba5", bg="#17191c")
        self.result_label.place(relx=0.5, rely=0.5, anchor="center")

        logs = tk.Frame(self.root, bg="white")
        logs.grid(row=3, column=0, sticky="nsew", padx=10, pady=(6, 0))
        logs.rowconfigure(1, weight=1)
        logs.columnconfigure(0, weight=1)
        log_header = tk.Frame(logs, bg="#e8edf2")
        log_header.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(log_header, text="运行日志", bg="#e8edf2", padx=9, pady=5).pack(side="left")
        ttk.Button(log_header, text="清空显示", command=self.clear_log).pack(side="right", padx=5)
        self.log_text = tk.Text(logs, bg="white", fg="#29333e", relief="flat",
                                wrap="word", font=("Microsoft YaHei UI", 10), padx=10, pady=8,
                                height=8, state="disabled")
        self.log_text.grid(row=1, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(logs, command=self.log_text.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.tag_configure("error", foreground="#bd2938")
        self.log_text.tag_configure("success", foreground="#16804c")

        bottom = tk.Frame(self.root, bg="#e5eaf0")
        bottom.grid(row=4, column=0, sticky="ew", padx=10, pady=(5, 10))
        self.signal_labels = {}
        for name in ("Ready", "Trigger", "Busy", "Done", "Result", "Ack", "Fault"):
            label = tk.Label(bottom, text=f"{name}: 0", bg="#e5eaf0", padx=7, pady=6)
            label.pack(side="left")
            self.signal_labels[name] = label
        tk.Label(bottom, textvariable=self.source_text, bg="#e5eaf0", fg="#80600b",
                 padx=8).pack(side="right")
        status = tk.Frame(self.root, bg="#f0f2f5")
        status.grid(row=5, column=0, sticky="ew", padx=10, pady=(0, 8))
        ttk.Label(status, textvariable=self.device_text).pack(side="left")
        ttk.Label(status, textvariable=self.status_text).pack(side="left", padx=15)
        ttk.Label(status, textvariable=self.user_text).pack(side="left", padx=15)
        ttk.Label(status, textvariable=self.recipe_text).pack(side="left", padx=15)
        ttk.Label(status, textvariable=self.detail_text).pack(side="right")

    def log(self, message, level="info"):
        line = f"{datetime.now():%H:%M:%S.%f}"[:-3] + "  " + message
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n", level)
        self.log_text.see("end")
        if int(self.log_text.index("end-1c").split(".")[0]) > 3000:
            self.log_text.delete("1.0", "301.0")
        self.log_text.configure(state="disabled")
        if level == "error":
            self.alarms.append(line)
            LOGGER.error(message)
        else:
            LOGGER.info(message)

    def clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def set_result(self, value):
        self.result_text.set(value)
        color = {"GO": "#24c66d", "NG": "#ef3948", "FAULT": "#ef3948"}.get(
            value, "#939ba5")
        self.result_label.configure(
            fg=color, font=("Arial", 112 if value in ("GO", "NG") else 48, "bold"))

    def update_signals(self):
        values = {
            "Ready": self.plc.ready and self.enabled and self.task is None,
            "Trigger": self.plc.trigger, "Busy": self.plc.busy, "Done": self.plc.done,
            "Result": self.plc.result, "Ack": self.plc.ack,
            "Fault": self.plc.fault or self.storage_fault is not None,
        }
        for name, value in values.items():
            text = "--" if value is None else str(int(value))
            self.signal_labels[name].configure(
                text=f"{name}: {text}",
                fg="#b82a3a" if name == "Fault" and value else "#12774a" if value else "#57616c")

    def submit(self, kind, function):
        if self.task is not None:
            return False
        self.task = kind
        def run():
            try:
                self.events.put((kind, True, function()))
            except Exception as exc:
                LOGGER.exception("%s failed", kind)
                self.events.put((kind, False, str(exc)))
        self.executor.submit(run)
        self.update_signals()
        return True

    def connect(self):
        if self.task or self.plc.connected:
            return
        if self.source == "file":
            if self.offline_image is None:
                self.choose_image()
            if self.offline_image is None:
                return
            self.plc.connected = True
            self.device_text.set("图像源：本地图片（离线）")
            self.status_text.set("就绪")
            self.log("离线图片已就绪；不使用相机，不输出实际 IO")
            self.update_signals()
            return
        selected = getattr(self, "selected_device", None)
        def open_device():
            devices = self.camera.enumerate()
            if not devices:
                self.camera.close()
                raise RuntimeError("没有枚举到海康 GigE / USB3 相机，请检查供电、连接和网卡")
            if selected is None and len(devices) != 1:
                raise RuntimeError("检测到多台相机，请在相机参数中选择设备")
            index = next((d["index"] for d in devices
                          if selected and (d["serial"], d["address"]) == selected), None)
            if selected and index is None:
                raise RuntimeError("所选相机已不在线，请重新枚举")
            return self.camera.open(index if selected else 0)
        self.status_text.set("正在连接")
        self.log("连接海康相机，配置单次软件触发；请在 MVS 中释放该设备")
        self.submit("connect", open_device)

    def startup_connect(self):
        self.startup_connect_timer = None
        if self.closing or self.plc.connected or self.task:
            return
        if self.source != "hik":
            self.status_text.set("离线模式：等待手动连接")
            self.log("当前图像源为离线模式，跳过相机自动连接")
            return
        self.startup_connect_attempt += 1
        self.log("启动自动连接海康相机")
        self.connect()

    def schedule_startup_connect_retry(self):
        if (self.closing or self.plc.connected or self.source != "hik"
                or self.startup_connect_timer is not None):
            return
        delay_seconds = min(30, 2 ** min(self.startup_connect_attempt, 5))
        self.status_text.set(f"相机连接失败，{delay_seconds} 秒后重试")
        self.log(f"相机自动重连将在 {delay_seconds} 秒后进行", "error")
        self.startup_connect_timer = self.root.after(
            delay_seconds * 1000, self.startup_connect)

    def load_hardware_settings(self):
        path = DATA / "hardware.json"
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            serial, address = data.get("camera_serial"), data.get("camera_address")
            if serial and address:
                self.selected_device = (str(serial), str(address))
        except (OSError, ValueError, TypeError):
            LOGGER.exception("相机硬件配置无效；启动时将使用唯一在线相机")

    def save_hardware_settings(self):
        path = DATA / "hardware.json"
        temporary = path.with_suffix(".tmp")
        selected = self.selected_device
        data = {
            "camera_serial": selected[0] if selected else None,
            "camera_address": selected[1] if selected else None,
        }
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def startup_tcp_listener(self):
        self.startup_tcp_timer = None
        if self.closing or self.tcp_plc.running.is_set():
            return
        self.start_tcp_listener(prompt=False)

    def start_tcp_listener(self, prompt=True):
        if self.tcp_plc.running.is_set():
            return
        if prompt and (self.task or self.plc.busy or self.plc.done or self.plc.ack):
            self.log("请等待检测和握手结束后启动 TCP")
            return
        port = self.tcp_port
        if prompt:
            port = simpledialog.askinteger(
                "S7-1500 TCP", "监听端口", initialvalue=self.tcp_port,
                minvalue=1, maxvalue=65535, parent=self.root)
        if port is None:
            return
        try:
            # 监听期间只接受网络触发，防止模拟按钮和 PLC 抢占同一相机。
            self.stop_plc_timers()
            self.plc.reset()
            self.tcp_plc.start(port)
            self.tcp_port = port
            self.status_text.set("正在启动 TCP 监听")
            self.log(f"启动 S7-1500 TCP 监听，端口 {port}")
        except (OSError, RuntimeError) as exc:
            self.log(f"无法启动 TCP 监听：{exc}", "error")

    def stop_tcp_listener(self):
        self.tcp_plc.stop()
        self.tcp_session = None
        self.log("已停止 S7-1500 TCP 监听")

    def disconnect(self):
        if self.task or self.plc.busy:
            self.log("设备操作进行中，暂不能断开", "error")
            return
        self.stop_timers()
        self.plc.connected = False
        self.plc.reset()
        self.status_text.set("正在断开")
        self.submit("disconnect", self.camera.close)

    def preview(self):
        if self.task or not self.plc.connected or self.plc.busy or self.plc.done or self.plc.ack:
            self.log("请先连接图像源，并等待本次检测及握手结束")
            return
        self.status_text.set("采图预览中")
        source = self.source
        def capture():
            return (self.offline_image.copy() if source == "file"
                    else self.camera.capture(self.timeout_ms)[0])
        self.submit("preview", capture)

    def trigger(self, high, from_tcp=False):
        if not from_tcp and self.tcp_plc.running.is_set():
            self.log("TCP监听期间请由 PLC 发送 TRIG，模拟触发已禁用")
            return
        if self.closing:
            return
        if high and (not self.enabled or self.task is not None and not self.plc.busy):
            self.log("未放行或设备操作进行中，忽略触发", "error")
            return
        if high and self.config.method == "text" and self.config.roi is None:
            self.log("文字检测尚未框选 ROI：先采图预览，在左图拖拽框选箱内文字区域")
            return
        if high and self.source == "hik" and self.config.box_corners is None:
            self.log("箱口四角尚未标定，拒绝真实相机检测", "error")
            return
        if high and self.barcode_recipe_error:
            self.log(self.barcode_recipe_error, "error")
            return
        if high and self.storage_fault:
            self.log("图片或记录保存故障尚未复位，拒绝新的检测触发", "error")
            return
        if high and self.storage_pending >= self.storage_limit:
            self.log("后台保存队列已满，拒绝新的检测触发", "error")
            return
        was_high = self.plc.trigger
        job = self.plc.set_trigger(high)
        if from_tcp:
            self.log(f"S7-1500 Trigger={int(high)}"
                     + ("，收到上升沿" if high and not was_high else ""))
        else:
            self.log(f"模拟 PLC Trigger={int(high)}"
                     + ("，上升沿" if high and not was_high else ""))
        self.update_signals()
        if job is None:
            if high and not was_high:
                self.log("本次上升沿未接受：未连接、忙碌、故障或等待 PLC 确认")
            return
        try:
            self.config.validate()
            config = self.config
            timeout, delay = self.timeout_ms, self.delay_s
            image = self.offline_image.copy() if self.source == "file" else None
        except Exception as exc:
            self.plc.fail(job)
            self.log(str(exc), "error")
            self.update_signals()
            return
        # 正式 TCP 检测不叠加模拟 sleep；收到请求后直接采图检测。
        if from_tcp:
            delay = 0
        self.set_result("--")
        try:
            self.original.show(None)
        except Exception as exc:
            self.log(f"清空检测图像失败，继续执行检测：{exc}", "error")
        self.detail_text.set("等待本次图像和检测结果")
        self.status_text.set(f"第 {job} 次检测中")
        self.log(f"任务 {job}：接受触发，Ready=0，Busy=1，开始采图")
        source, product = self.source, self.product
        recipe_id, recipe_name = self.active_recipe_id, self.active_recipe_name
        accepted_at = time.perf_counter()
        def detect():
            captured, frame_id = ((image, f"offline-{job}") if image is not None
                                  else self.camera.capture(timeout))
            if delay:
                time.sleep(delay)
            result = inspect(captured, config)
            elapsed = (time.perf_counter() - accepted_at) * 1000
            record = self.build_record(
                job, frame_id, result, elapsed, config, source, product,
                recipe_id, recipe_name)
            return job, captured, frame_id, result, elapsed, record
        self.submit("inspect", detect)

    def pulse(self):
        if self.plc.trigger:
            self.log("Trigger 当前为高，需先置低才能产生新的上升沿")
            return
        self.trigger(True)
        self.cancel_timer("pulse_timer")
        self.pulse_timer = self.root.after(100, lambda: self.trigger(False))

    def acknowledge(self, from_tcp=False):
        if not from_tcp and self.tcp_plc.running.is_set():
            self.log("TCP 模式由程序自动完成内部握手")
            return
        self.cancel_timer("ack_timer")
        if self.plc.acknowledge():
            self.log(("PLC" if from_tcp else "模拟 PLC") + " 已读取 Result，Ack=1；视觉 Done=0")
            if from_tcp:
                # TCP 请求/应答是一笔事务；回包后立即就绪，避免 PLC 下一箱撞上延时复位。
                self.plc.release_ack()
            else:
                self.cancel_timer("release_timer")
                self.release_timer = self.root.after(100, self.release_ack)
            self.status_text.set("PLC 已确认")
            self.update_signals()

    def release_ack(self):
        self.release_timer = None
        self.plc.release_ack()
        self.status_text.set("就绪" if self.plc.ready else "等待触发回低")
        self.update_signals()

    def schedule_cycle(self):
        self.cancel_timer("cycle_timer")
        if not self.auto_cycle.get():
            return
        if self.tcp_plc.running.is_set():
            self.auto_cycle.set(False)
            self.log("TCP监听期间不运行模拟周期触发")
            return
        try:
            seconds = float(self.period.get())
            if not 0.2 <= seconds <= 3600:
                raise ValueError()
        except ValueError:
            self.auto_cycle.set(False)
            messagebox.showerror("周期参数", "周期应在 0.2 到 3600 秒之间")
            return
        def tick():
            self.cycle_timer = None
            if self.plc.ready and self.enabled and self.task is None:
                self.pulse()
            self.schedule_cycle()
        self.cycle_timer = self.root.after(round(seconds * 1000), tick)

    def cancel_timer(self, name):
        handle = getattr(self, name)
        if handle is not None:
            self.root.after_cancel(handle)
            setattr(self, name, None)

    def stop_timers(self):
        self.auto_cycle.set(False)
        for name in (
                "pulse_timer", "ack_timer", "release_timer", "cycle_timer",
                "startup_connect_timer", "startup_tcp_timer"):
            self.cancel_timer(name)

    def stop_plc_timers(self):
        self.auto_cycle.set(False)
        for name in ("pulse_timer", "ack_timer", "release_timer", "cycle_timer"):
            self.cancel_timer(name)

    def handle_tcp_event(self, event, data):
        if event == "listening":
            self.status_text.set(f"TCP监听中：0.0.0.0:{data}")
            self.log(f"S7-1500 可连接控制器 TCP 端口 {data}", "success")
        elif event == "connected":
            session, (address, port) = data
            self.tcp_session = session
            self.stop_plc_timers()
            self.plc.trigger = False
            self.source_text.set("海康相机 / S7-1500 TCP")
            self.status_text.set(f"PLC已连接：{address}")
            self.log(f"S7-1500 已连接：{address}:{port}", "success")
        elif event == "disconnected":
            if data == self.tcp_session:
                self.tcp_session = None
            self.source_text.set("海康相机 / TCP等待PLC")
            self.status_text.set("PLC连接断开")
            self.log("S7-1500 TCP连接已断开", "error")
        elif event == "stopped":
            self.tcp_session = None
            if not self.closing:
                self.status_text.set("TCP监听已停止")
        elif event == "error":
            self.log(data, "error")
        elif event == "message":
            session, message = data
            if session != self.tcp_session:
                return
            if message == "TRIG":
                self.handle_tcp_trigger()
        elif event == "invalid":
            session, value = data
            if session == self.tcp_session:
                self.log(f"收到无效 PLC 字节 0x{value:02X}，返回 2", "error")
                self.tcp_plc.send_result(2, session)
        self.update_signals()

    def handle_tcp_trigger(self):
        # 2 表示本次未通过，或系统忙碌/故障而未执行检测。
        if not self.plc.ready or not self.enabled or self.task is not None:
            self.tcp_plc.send_result(2, self.tcp_session)
            self.log("PLC 请求到达时系统未就绪，返回 2", "error")
            return
        if (self.config.method == "text" and self.config.roi is None
                or self.source == "hik" and self.config.box_corners is None
                or self.barcode_recipe_error or self.storage_fault
                or self.storage_pending >= self.storage_limit):
            self.tcp_plc.send_result(2, self.tcp_session)
            self.log("检测条件未满足，返回 2", "error")
            return
        try:
            self.config.validate()
        except ValueError as exc:
            self.tcp_plc.send_result(2, self.tcp_session)
            self.log(f"检测参数无效，返回 2：{exc}", "error")
            return

        # 复用现有状态机产生一个内部触发沿，并绑定当前 TCP 连接。
        previous_job = self.plc.sequence
        self.trigger(True, from_tcp=True)
        job = (self.plc.active_job if self.plc.sequence != previous_job
               and self.plc.busy and self.task == "inspect" else None)
        self.trigger(False, from_tcp=True)
        if job is None:
            return
        self.tcp_jobs[job] = self.tcp_session

    def fail_tcp_job(self, job):
        # 单字节协议将拍照/算法故障映射为 2；详细原因保留在本地日志。
        pending = self.tcp_jobs.pop(job, None)
        if pending is not None:
            self.tcp_plc.send_result(2, pending)

    def poll(self):
        try:
            while True:
                kind, success, payload = self.events.get_nowait()
                if self.closing:
                    if kind == "shutdown":
                        self.task = None
                    elif kind in ("storage", "retention"):
                        self.storage_pending = max(0, self.storage_pending - 1)
                        if kind == "retention":
                            self.retention_running = False
                    continue
                if kind not in ("storage", "tcp"):
                    self.task = None
                if kind == "tcp":
                    # 网络事件不能清空 self.task，否则会允许第二次相机操作插入。
                    event, data = payload
                    self.handle_tcp_event(event, data)
                    continue
                if kind == "storage":
                    self.storage_pending = max(0, self.storage_pending - 1)
                    if success:
                        job, stored_record = payload
                        for record in reversed(self.records):
                            if record.get("job") == job and record.get("time") == stored_record.get("time"):
                                record.update(stored_record)
                                break
                        if self.last_record and self.last_record.get("job") == job:
                            self.last_record.update(stored_record)
                    else:
                        job, error = payload
                        self.storage_fault = error
                        self.enabled = False
                        self.status_text.set("数据保存故障，已暂停")
                        self.log(
                            f"任务 {job} 检测结果已返回 PLC，但图片或记录保存失败：{error}",
                            "error")
                    self.update_signals()
                    continue
                if kind == "retention":
                    self.storage_pending = max(0, self.storage_pending - 1)
                    self.retention_running = False
                    if success and payload:
                        self.log(f"已自动清理超过三个月的图片：{payload} 张")
                    elif not success:
                        self.log(f"自动清理过期图片失败：{payload}", "error")
                    if not self.closing:
                        self.root.after(24 * 60 * 60 * 1000, self.start_retention_cleanup)
                    self.update_signals()
                    continue
                if not success:
                    if kind == "inspect":
                        failed_job = self.plc.active_job
                        self.plc.fail(self.plc.active_job)
                        self.fail_tcp_job(failed_job)
                        self.set_result("FAULT")
                        self.detail_text.set("本次无有效检测结果")
                        self.status_text.set("故障")
                        self.log(payload, "error")
                    elif kind == "connect":
                        self.status_text.set("相机连接失败")
                        self.log(payload, "error")
                        self.schedule_startup_connect_retry()
                    else:
                        self.status_text.set("操作失败")
                        self.log(payload, "error")
                elif kind == "connect":
                    self.plc.reset()
                    self.plc.connected = True
                    self.startup_connect_attempt = 0
                    if self.startup_connect_timer is not None:
                        self.cancel_timer("startup_connect_timer")
                    self.device_text.set("相机：" + payload)
                    self.status_text.set("就绪")
                    self.log("相机连接成功：" + payload, "success")
                elif kind == "disconnect":
                    self.device_text.set("相机：未连接")
                    self.status_text.set("未连接")
                    self.log("已断开相机，已恢复触发参数")
                elif kind == "preview":
                    self.image = payload
                    self.show_roi()
                    self.status_text.set("预览完成")
                    self.log("预览完成，可在左图拖拽框选箱内文字区域；本次不输出 Done")
                elif kind == "enumerate":
                    self.devices = payload
                    if self.device_combo.winfo_exists():
                        self.device_combo["values"] = [
                            f"{d['model']} | {d['address']} | {d['serial']}" for d in payload]
                        if payload:
                            self.device_combo.current(0)
                    self.log(f"枚举完成，共 {len(payload)} 台海康相机")
                elif kind == "inspect":
                    try:
                        self.finish(payload)
                    except Exception as exc:
                        self.fail_tcp_job(self.plc.active_job)
                        self.plc.fail(self.plc.active_job)
                        self.set_result("FAULT")
                        self.status_text.set("故障")
                        self.log(f"检测结果处理失败：{exc}", "error")
                self.update_signals()
        except queue.Empty:
            pass
        if self.closing:
            if self.task is None and self.storage_pending == 0:
                self.executor.shutdown(wait=False)
                self.storage_executor.shutdown(wait=False)
                LOGGER.removeHandler(self.log_handler)
                self.log_handler.close()
                self.closed = True
                self.root.destroy()
                return
        self.root.after(20, self.poll)

    def finish(self, payload):
        job, image, frame_id, result, elapsed, record = payload
        if job != self.plc.active_job:
            self.log(f"忽略过期任务 {job} 的结果", "error")
            return
        self.image = image
        verdict = "GO" if result.go else "NG"
        tcp_job = self.tcp_jobs.get(job)
        self.last_record = record
        self.records.append(record)
        self.submit_storage(record, image)
        if not self.plc.complete(job, result.go):
            raise RuntimeError(f"任务 {job} 状态已变化，未输出 Done")
        self.tcp_jobs.pop(job, None)
        if tcp_job is not None:
            # 返回严格一个字节：1=GO，2=NG。UI 刷新和文件保存不阻塞回传。
            code = 1 if result.go else 2
            if self.tcp_plc.send_result(code, tcp_job):
                self.log(f"TCP 回传 BYTE {code}（{verdict}）")
            else:
                self.log("TCP 结果发送失败；检查 PLC 连接和套接字", "error")
        metric = "文字占比" if record["config"]["method"] == "text" else "面积占比"
        self.log(f"任务 {job}：帧 {frame_id}，检测 {verdict}，{metric} {result.ratio:.2%}，"
                 f"笔画块 {result.components}，"
                 f"耗时 {elapsed:.0f} ms", "success" if result.go else "info")
        if tcp_job is None:
            self.log(f"模拟回传：Result={int(result.go)} 已锁存，Done 从 0→1；等待 PLC 确认")
        else:
            # 协议没有 ACK 字节，发送结果后复位本机状态，等待 PLC 下一字节请求。
            self.acknowledge(from_tcp=True)
        self.status_text.set("等待 PLC 确认" if tcp_job is None else "TCP结果已发送")
        try:
            self.original.show(result.annotated)
            self.set_result(verdict)
            self.detail_text.set(
                f"{metric} {result.ratio:.2%}   灰度 {result.mean_gray:.1f}   耗时 {elapsed:.0f} ms")
        except Exception as exc:
            self.status_text.set("检测完成，界面显示异常")
            self.log(f"任务 {job} 已完成，但界面刷新失败：{exc}", "error")
        if self.auto_ack.get() and tcp_job is None:
            self.cancel_timer("ack_timer")
            self.ack_timer = self.root.after(400, self.acknowledge)

    @staticmethod
    def build_record(job, frame_id, result, elapsed, config, source, product,
                     recipe_id=None, recipe_name=None):
        captured_at = datetime.now()
        verdict = "GO" if result.go else "NG"
        return {
            "time": captured_at.isoformat(timespec="milliseconds"), "job": job,
            "order_no": product, "product": product, "source": source, "frame": frame_id,
            "recipe_id": recipe_id, "recipe_name": recipe_name,
            "result": verdict, "ratio": result.ratio, "mean_gray": result.mean_gray,
            "components": result.components,
            "elapsed_ms": elapsed, "config": config.to_dict(),
        }

    @staticmethod
    def store_record(record, image):
        stored = dict(record)
        captured_at = datetime.fromisoformat(stored["time"])
        verdict = stored["result"]
        try:
            if verdict == "NG":
                stored.update(save_detection_images(
                    DATA, captured_at, stored["job"], verdict, image))
            with (DATA / "records.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(stored, ensure_ascii=False) + "\n")
        except Exception as exc:
            raise OSError(f"任务 {stored['job']} 保存失败：{exc}") from exc
        return stored

    def submit_storage(self, record, image):
        if self.storage_pending >= self.storage_limit:
            raise OSError("后台保存队列已满")
        self.storage_pending += 1
        job = record["job"]
        def run():
            try:
                stored = self.store_record(record, image)
                self.events.put(("storage", True, (job, stored)))
            except Exception as exc:
                LOGGER.exception("storage failed for job %s", job)
                self.events.put(("storage", False, (job, str(exc))))
        try:
            self.storage_executor.submit(run)
        except Exception:
            self.storage_pending -= 1
            raise

    def start_retention_cleanup(self):
        if self.closing or self.retention_running:
            return
        self.retention_running = True
        self.storage_pending += 1

        def run():
            try:
                deleted = purge_expired_images(DATA)
                self.events.put(("retention", True, deleted))
            except Exception as exc:
                LOGGER.exception("image retention cleanup failed")
                self.events.put(("retention", False, str(exc)))

        try:
            self.storage_executor.submit(run)
        except Exception:
            self.storage_pending -= 1
            self.retention_running = False
            raise

    def reset(self):
        if self.task or self.plc.busy:
            self.log("检测或设备操作尚未结束，暂不能复位")
            return
        self.stop_timers()
        self.plc.reset()
        self.storage_fault = None
        self.set_result("--")
        self.status_text.set("就绪" if self.plc.connected else "未连接")
        self.log("报警已复位，旧结果已清除")
        self.detail_text.set("面积 --   灰度 --   耗时 --")
        self.update_signals()

    def toggle_enabled(self):
        self.enabled = not self.enabled
        self.log("已放行，允许接受新触发" if self.enabled else "已暂停接受新触发")
        self.status_text.set("放行" if self.enabled else "暂停")
        self.update_signals()

    def can_edit(self):
        if self.task or self.plc.busy or self.plc.done or self.plc.ack or self.plc.trigger:
            messagebox.showinfo("参数", "请等待本次检测及 PLC 握手完成后修改参数")
            return False
        return True

    def set_roi(self, roi):
        if not self.can_edit():
            return
        self.config = replace(self.config, roi=roi)
        self.persist_active_recipe()
        self.show_roi()
        self.log(f"检测区域已设置为 x={roi[0]}, y={roi[1]}, w={roi[2]}, h={roi[3]}")

    def calibrate_box_corners(self):
        if not self.can_edit():
            return
        if self.image is None:
            messagebox.showinfo("箱口标定", "请先点击“采图预览”获取当前画面")
            return
        self.original.begin_box_calibration()
        self.status_text.set("请依次点击箱口左上、右上、右下、左下四角")
        self.log("开始箱口四角标定：请按左上、右上、右下、左下顺序点击")

    def set_box_corners(self, corners):
        if not self.can_edit():
            return
        try:
            corners = tuple((int(x), int(y)) for x, y in corners)
            self.config = replace(self.config, box_corners=corners)
            self.config.validate()
            self.persist_active_recipe()
            self.show_roi()
            self.status_text.set("箱口四角已标定")
            self.log(f"箱口四角已保存：{corners}", "success")
        except (ValueError, TypeError) as exc:
            messagebox.showerror("箱口标定无效", str(exc), parent=self.root)

    def show_roi(self):
        if self.image is None:
            return
        shown = (cv2.cvtColor(self.image, cv2.COLOR_GRAY2BGR)
                 if self.image.ndim == 2 else self.image.copy())
        if self.config.roi:
            x, y, w, h = self.config.roi
            cv2.rectangle(shown, (x, y), (x + w - 1, y + h - 1), (255, 200, 30), 2)
        if self.config.box_corners:
            corners = np.asarray(self.config.box_corners, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(shown, [corners], True, (0, 180, 255), 2)
            for index, (x, y) in enumerate(self.config.box_corners, 1):
                cv2.circle(shown, (x, y), 6, (0, 255, 255), -1)
                cv2.putText(shown, str(index), (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        self.original.show(shown)
        self.set_result("--")
        self.detail_text.set("参数已修改，等待下次检测")

    def settings(self):
        is_manager = True
        if is_manager:
            if not self.can_edit():
                return
        elif self.task or self.plc.busy or self.plc.done or self.plc.ack or self.plc.trigger:
            messagebox.showinfo("产品设置", "请等待本次检测及 PLC 握手完成后扫码")
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("产品设置与检测参数")
        dialog.resizable(False, False)
        variables = {
            "order_no": tk.StringVar(value=self.product),
            "threshold": tk.StringVar(value=str(self.config.threshold)),
            "min_ratio": tk.StringVar(value=f"{self.config.min_ratio * 100:g}"),
            "max_ratio": tk.StringVar(value=f"{self.config.max_ratio * 100:g}"),
            "roi": tk.StringVar(value="" if self.config.roi is None
                               else ",".join(map(str, self.config.roi))),
            "box_corners": tk.StringVar(
                value="" if self.config.box_corners is None else ";".join(
                    f"{x},{y}" for x, y in self.config.box_corners)),
            "max_tilt": tk.StringVar(value=f"{self.config.max_tilt_degrees:g}"),
            "position_tolerance": tk.StringVar(
                value=f"{self.config.position_tolerance_px:g}"),
            "delay": tk.StringVar(value=str(self.delay_s)),
            "block": tk.StringVar(value=str(self.config.text_block)),
            "offset": tk.StringVar(value=str(self.config.text_offset)),
            "components": tk.StringVar(value=str(self.config.min_components)),
        }
        ttk.Label(dialog, text="扫码器（模拟）").grid(
            row=0, column=0, sticky="w", padx=16, pady=9)
        barcode_status = tk.StringVar(value="等待扫码")
        ttk.Label(dialog, textvariable=barcode_status).grid(
            row=0, column=1, sticky="w", padx=16, pady=9)
        ttk.Label(dialog, text="订单号/条形码").grid(
            row=1, column=0, sticky="w", padx=16, pady=9)
        barcode = ttk.Entry(dialog, textvariable=variables["order_no"], width=29)
        barcode.grid(row=1, column=1, padx=16, pady=9)
        def simulate_scan(event=None):
            value = barcode.get().strip()
            if not value:
                barcode_status.set("请输入订单号后再模拟扫码")
                barcode.focus_set()
                return
            try:
                previous_recipe = self.active_recipe_id
                barcode_status.set(self.set_order_number(value, save=True))
                barcode.selection_range(0, "end")
                if self.active_recipe_id != previous_recipe:
                    dialog.destroy()
            except ValueError as exc:
                barcode_status.set(str(exc))
        ttk.Button(dialog, text="模拟扫码", command=simulate_scan).grid(
            row=1, column=2, padx=(0, 16), pady=9)
        barcode.bind("<Return>", simulate_scan)
        labels = [("灰度阈值 (0–255)", "threshold"),
                  ("面积下限 (%)", "min_ratio"), ("面积上限 (%)", "max_ratio"),
                  ("ROI x,y,w,h（文字模式必填）", "roi"),
                  ("箱口四角 x,y;...（可用按钮标定）", "box_corners"),
                  ("最大允许倾斜角（度）", "max_tilt"),
                  ("箱口位置容差（像素）", "position_tolerance"),
                  ("模拟处理延时 (秒)", "delay")]
        entries = {}
        for row, (text, key) in enumerate(labels, 2):
            ttk.Label(dialog, text=text).grid(row=row, column=0, sticky="w", padx=16, pady=9)
            entries[key] = ttk.Entry(dialog, textvariable=variables[key], width=29)
            entries[key].grid(row=row, column=1, padx=16, pady=9)
        polarity = tk.StringVar(value="亮区域" if self.config.polarity == "bright" else "暗区域")
        ttk.Label(dialog, text="目标极性").grid(row=10, column=0, sticky="w", padx=16, pady=9)
        polarity_box = ttk.Combobox(dialog, values=("亮区域", "暗区域"), textvariable=polarity,
                                    state="readonly", width=26)
        polarity_box.grid(row=10, column=1, padx=16, pady=9)
        method = tk.StringVar(value="文字特征" if self.config.method == "text" else "灰度面积")
        ttk.Label(dialog, text="检测方式").grid(row=11, column=0, sticky="w", padx=16, pady=9)
        method_box = ttk.Combobox(dialog, values=("文字特征", "灰度面积"), textvariable=method,
                                 state="readonly", width=26)
        method_box.grid(row=11, column=1, padx=16, pady=9)
        for row, (text, key) in enumerate(
                (("文字邻域（奇数）", "block"), ("文字对比阈值", "offset"),
                 ("最少笔画块数", "components")), 12):
            ttk.Label(dialog, text=text).grid(row=row, column=0, sticky="w", padx=16, pady=9)
            entries[key] = ttk.Entry(dialog, textvariable=variables[key], width=29)
            entries[key].grid(row=row, column=1, padx=16, pady=9)
        def update_mode(event=None):
            text_mode = method.get() == "文字特征"
            entries["threshold"].configure(state="disabled" if text_mode else "normal")
            polarity_box.configure(state="disabled" if text_mode else "readonly")
            for key in ("block", "offset", "components"):
                entries[key].configure(state="normal" if text_mode else "disabled")
            if event:
                variables["min_ratio"].set("1" if text_mode else "5")
                variables["max_ratio"].set("40" if text_mode else "85")
        method_box.bind("<<ComboboxSelected>>", update_mode)
        update_mode()
        if not is_manager:
            for widget in entries.values():
                widget.configure(state="disabled")
            polarity_box.configure(state="disabled")
            method_box.configure(state="disabled")
        def apply():
            try:
                if not is_manager:
                    dialog.destroy()
                    return
                raw = variables["roi"].get().strip()
                roi = tuple(int(v.strip()) for v in raw.split(",")) if raw else None
                if roi and (len(roi) != 4 or min(roi[:2]) < 0 or min(roi[2:]) <= 0):
                    raise ValueError("ROI 应为 x,y,w,h，宽高必须大于零")
                corners_raw = variables["box_corners"].get().strip()
                corners = None
                if corners_raw:
                    corners = tuple(
                        tuple(int(value.strip()) for value in point.split(","))
                        for point in corners_raw.split(";")
                    )
                    if len(corners) != 4 or any(len(point) != 2 for point in corners):
                        raise ValueError("箱口四角必须是四组 x,y 坐标")
                config = DetectionConfig(
                    threshold=int(variables["threshold"].get()),
                    polarity="bright" if polarity.get() == "亮区域" else "dark",
                    min_ratio=float(variables["min_ratio"].get()) / 100,
                    max_ratio=float(variables["max_ratio"].get()) / 100, roi=roi,
                    box_corners=corners,
                    max_tilt_degrees=float(variables["max_tilt"].get()),
                    position_tolerance_px=float(variables["position_tolerance"].get()),
                    method="text" if method.get() == "文字特征" else "gray",
                    text_block=int(variables["block"].get()),
                    text_offset=int(variables["offset"].get()),
                    min_components=int(variables["components"].get()))
                config.validate()
                delay = float(variables["delay"].get())
                if not 0 <= delay <= 15:
                    raise ValueError("模拟处理延时应在 0 到 15 秒之间")
                if self.image is not None:
                    inspect(self.image, config)
                self.config, self.delay_s = config, delay
                self.persist_active_recipe()
                self.show_roi()
                self.log(f"参数已保存：{method.get()}，占比范围 "
                         f"{config.min_ratio:.1%}–{config.max_ratio:.1%}")
                dialog.destroy()
            except (ValueError, TypeError) as exc:
                messagebox.showerror("参数无效", str(exc), parent=dialog)
        ttk.Button(dialog, text="保存", command=apply).grid(
            row=16, column=1, sticky="e", padx=16, pady=14)
        dialog.transient(self.root)
        dialog.grab_set()

    def camera_settings(self):
        if not self.can_edit():
            return
        if self.plc.connected:
            messagebox.showinfo("相机参数", "请先断开图像源再更改连接参数")
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("相机参数")
        dialog.geometry("650x280")
        ttk.Label(dialog, text="图像源").grid(row=0, column=0, padx=15, pady=15)
        source = tk.StringVar(value="海康相机" if self.source == "hik" else "本地图片（离线）")
        ttk.Combobox(dialog, values=("海康相机", "本地图片（离线）"), state="readonly",
                     textvariable=source, width=42).grid(row=0, column=1, sticky="ew")
        ttk.Label(dialog, text="设备").grid(row=1, column=0, padx=15, pady=15)
        self.device_combo = ttk.Combobox(dialog, state="readonly", width=48)
        self.device_combo.grid(row=1, column=1)
        def enumerate_devices():
            if self.task:
                return
            self.submit("enumerate", self.camera.enumerate)
        ttk.Button(dialog, text="枚举", command=enumerate_devices).grid(row=1, column=2, padx=10)
        ttk.Label(dialog, text="采图超时 (ms)").grid(row=2, column=0, padx=15, pady=15)
        timeout = tk.StringVar(value=str(self.timeout_ms))
        ttk.Entry(dialog, textvariable=timeout).grid(row=2, column=1, sticky="ew")
        def apply():
            if self.task:
                return
            try:
                value = int(timeout.get())
                if not 50 <= value <= 30000:
                    raise ValueError("采图超时应在 50 到 30000 ms 之间")
                self.timeout_ms = value
                self.source = "hik" if source.get() == "海康相机" else "file"
                index = self.device_combo.current()
                if index >= 0:
                    device = self.devices[index]
                    self.selected_device = device["serial"], device["address"]
                self.save_hardware_settings()
                self.source_text.set("海康相机 / 模拟 PLC" if self.source == "hik"
                                     else "离线图片 / 模拟 PLC")
                self.persist_active_recipe()
                dialog.destroy()
                if self.source == "file":
                    self.choose_image()
            except ValueError as exc:
                messagebox.showerror("参数无效", str(exc), parent=dialog)
        ttk.Button(dialog, text="保存", command=apply).grid(row=3, column=1, sticky="e", pady=15)
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.protocol("WM_DELETE_WINDOW",
                        lambda: dialog.destroy() if self.task is None else None)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="选择离线检测图片", filetypes=[("图像", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if not path:
            return
        try:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("无法读取图片")
            self.offline_image = image
            self.image = image.copy()
            self.show_roi()
            self.log("已加载离线图片：" + path)
        except Exception as exc:
            messagebox.showerror("读取图片失败", str(exc))

    def recipes(self):
        is_manager = True
        if is_manager and not self.can_edit():
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("配方管理")
        dialog.geometry("820x540")
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(0, weight=1)
        columns = ("name", "prefixes", "active")
        tree = ttk.Treeview(dialog, columns=columns, show="headings", height=11)
        for key, title, width in (
                ("name", "配方名称", 220), ("prefixes", "条码前缀", 360),
                ("active", "状态", 100)):
            tree.heading(key, text=title)
            tree.column(key, width=width, anchor="w" if key != "active" else "center")
        tree.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=14, pady=(14, 8))
        scrollbar = ttk.Scrollbar(dialog, orient="vertical", command=tree.yview)
        scrollbar.grid(row=0, column=2, sticky="ns", pady=(14, 8))
        tree.configure(yscrollcommand=scrollbar.set)

        form = ttk.Frame(dialog)
        form.grid(row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=8)
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="配方名称").grid(row=0, column=0, padx=(0, 8), pady=5, sticky="w")
        name_var = tk.StringVar()
        name_entry = ttk.Entry(form, textvariable=name_var)
        name_entry.grid(row=0, column=1, sticky="ew", pady=5)
        ttk.Label(form, text="条码前缀（逗号分隔）").grid(
            row=1, column=0, padx=(0, 8), pady=5, sticky="w")
        prefixes_var = tk.StringVar()
        prefixes_entry = ttk.Entry(form, textvariable=prefixes_var)
        prefixes_entry.grid(row=1, column=1, sticky="ew", pady=5)
        ttk.Label(
            form, text="扫码内容匹配前缀后自动切换配方；留空则需手动选择。",
            foreground="#58636f"
        ).grid(row=2, column=1, sticky="w", pady=(2, 5))
        if not is_manager:
            name_entry.configure(state="disabled")
            prefixes_entry.configure(state="disabled")

        def selected_recipe_id():
            selection = tree.selection()
            return selection[0] if selection else None

        def refresh(select_id=None):
            for item in tree.get_children():
                tree.delete(item)
            active_id = self.active_recipe_id
            recipes = self.recipe_store.list()
            for recipe in recipes:
                tree.insert(
                    "", "end", iid=recipe["id"],
                    values=(recipe["name"], ", ".join(recipe["barcode_prefixes"]),
                            "使用中" if recipe["id"] == active_id else ""),
                )
            target = select_id or active_id or (recipes[0]["id"] if recipes else None)
            if target and tree.exists(target):
                tree.selection_set(target)
                tree.focus(target)
                show_selected()
            else:
                name_var.set("")
                prefixes_var.set("")

        def show_selected(event=None):
            recipe_id = selected_recipe_id()
            if not recipe_id:
                return
            recipe = self.recipe_store.get(recipe_id)
            name_var.set(recipe["name"])
            prefixes_var.set(", ".join(recipe["barcode_prefixes"]))

        tree.bind("<<TreeviewSelect>>", show_selected)

        def activate():
            recipe_id = selected_recipe_id()
            if not recipe_id:
                messagebox.showinfo("配方管理", "请先选择配方", parent=dialog)
                return
            if self.task or self.plc.busy or self.plc.done or self.plc.ack or self.plc.trigger:
                messagebox.showinfo("配方管理", "检测或 PLC 握手期间不能切换配方", parent=dialog)
                return
            try:
                self.activate_recipe(recipe_id)
                refresh(recipe_id)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                messagebox.showerror("配方无效", str(exc), parent=dialog)

        def current_recipe(name, prefixes, recipe_id=None):
            return {
                "id": recipe_id,
                "name": name,
                "version": 1,
                **self.recipe_settings_dict(),
                "barcode_prefixes": [value.strip() for value in prefixes.split(",")
                                     if value.strip()],
            }

        def save_new():
            try:
                recipe = current_recipe(name_var.get(), prefixes_var.get())
                self.validate_recipe(recipe)
                recipe = self.recipe_store.save(recipe)
                self.activate_recipe(recipe["id"])
                refresh(recipe["id"])
                self.log(f"已创建并启用配方：{recipe['name']}")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                messagebox.showerror("保存失败", str(exc), parent=dialog)

        def overwrite_current():
            recipe_id = selected_recipe_id()
            if not recipe_id:
                return
            try:
                existing = self.recipe_store.get(recipe_id)
                recipe = current_recipe(
                    name_var.get(), prefixes_var.get(), recipe_id=recipe_id)
                recipe["version"] = existing["version"] + 1
                self.validate_recipe(recipe)
                self.recipe_store.save(recipe)
                if recipe_id == self.active_recipe_id:
                    self.activate_recipe(recipe_id)
                self.set_order_number(self.product, save=False)
                refresh(recipe_id)
                self.log(f"已用当前参数更新配方：{recipe['name']}")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                messagebox.showerror("保存失败", str(exc), parent=dialog)

        def save_metadata():
            recipe_id = selected_recipe_id()
            if not recipe_id:
                return
            try:
                recipe = self.recipe_store.get(recipe_id)
                recipe["name"] = name_var.get()
                recipe["barcode_prefixes"] = [
                    value.strip() for value in prefixes_var.get().split(",") if value.strip()
                ]
                recipe["version"] += 1
                self.validate_recipe(recipe)
                self.recipe_store.save(recipe)
                if recipe_id == self.active_recipe_id:
                    self.active_recipe_name = recipe["name"]
                    self.recipe_text.set(f"配方：{recipe['name']}")
                self.set_order_number(self.product, save=False)
                refresh(recipe_id)
                self.log(f"已保存配方名称和条码前缀：{recipe['name']}")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                messagebox.showerror("保存失败", str(exc), parent=dialog)

        def duplicate():
            recipe_id = selected_recipe_id()
            if not recipe_id:
                return
            source = self.recipe_store.get(recipe_id)
            copied = dict(source)
            copied.pop("id", None)
            copied["name"] = simpledialog.askstring(
                "复制配方", "新配方名称：", initialvalue=f"{source['name']} 副本",
                parent=dialog)
            if not copied["name"]:
                return
            copied["barcode_prefixes"] = []
            try:
                recipe = self.recipe_store.save(copied)
                refresh(recipe["id"])
                self.log(f"已复制配方：{source['name']} → {recipe['name']}")
            except (OSError, ValueError, TypeError) as exc:
                messagebox.showerror("复制失败", str(exc), parent=dialog)

        def delete():
            recipe_id = selected_recipe_id()
            if not recipe_id:
                return
            try:
                self.recipe_store.delete(recipe_id)
                refresh()
                self.log("已删除配方")
            except (OSError, ValueError) as exc:
                messagebox.showerror("删除失败", str(exc), parent=dialog)

        def export():
            recipe_id = selected_recipe_id()
            if not recipe_id:
                return
            path = filedialog.asksaveasfilename(
                defaultextension=".json", filetypes=[("JSON 配方", "*.json")],
                initialfile=f"{self.recipe_store.get(recipe_id)['name']}.json")
            if path:
                try:
                    Path(path).write_text(json.dumps(
                        self.recipe_store.get(recipe_id), ensure_ascii=False, indent=2),
                        encoding="utf-8")
                    self.log("配方已导出：" + path)
                except OSError as exc:
                    messagebox.showerror("导出失败", str(exc), parent=dialog)

        def import_recipe():
            path = filedialog.askopenfilename(filetypes=[("JSON 配方", "*.json")])
            if not path:
                return
            try:
                imported = json.loads(Path(path).read_text(encoding="utf-8"))
                imported.setdefault("name", Path(path).stem)
                imported.pop("id", None)
                self.validate_recipe(imported)
                recipe = self.recipe_store.save(imported)
                refresh(recipe["id"])
                self.log(f"配方已导入：{recipe['name']}")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                messagebox.showerror("导入失败", str(exc), parent=dialog)

        buttons = ttk.Frame(dialog)
        buttons.grid(row=2, column=0, columnspan=3, sticky="ew", padx=14, pady=(4, 14))
        ttk.Button(buttons, text="启用选中配方", command=activate).pack(side="left")
        if is_manager:
            ttk.Button(buttons, text="新建并启用（当前参数）",
                       command=save_new).pack(side="left", padx=5)
            ttk.Button(buttons, text="覆盖为当前参数",
                       command=overwrite_current).pack(side="left", padx=5)
            ttk.Button(buttons, text="保存名称/前缀",
                       command=save_metadata).pack(side="left", padx=5)
            ttk.Button(buttons, text="复制", command=duplicate).pack(side="left", padx=5)
            ttk.Button(buttons, text="删除", command=delete).pack(side="left", padx=5)
            ttk.Button(buttons, text="导入", command=import_recipe).pack(side="right", padx=5)
            ttk.Button(buttons, text="导出", command=export).pack(side="right", padx=5)
        else:
            ttk.Button(buttons, text="导出", command=export).pack(side="right")
        refresh()
        dialog.transient(self.root)
        dialog.grab_set()

    def history(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("数据记录")
        dialog.geometry("960x500")
        keys = ("time", "job", "order_no", "recipe_name", "source",
                "result", "ratio", "elapsed_ms")
        tree = ttk.Treeview(dialog, columns=keys, show="headings")
        for key, title in zip(
                keys, ("时间", "任务", "订单号", "配方", "图像源",
                       "结果", "面积占比", "耗时 ms")):
            tree.heading(key, text=title)
            tree.column(key, width=190 if key == "time" else 125, anchor="center")
        tree.pack(fill="both", expand=True)
        records = self.read_records()
        for record in records[-1000:]:
            tree.insert("", "end", values=[
                record["time"], record["job"],
                record.get("order_no", record.get("product", "")),
                record.get("recipe_name", ""),
                record["source"], record["result"],
                f"{record['ratio']:.2%}", f"{record['elapsed_ms']:.0f}"])
        def export():
            filename = filedialog.asksaveasfilename(
                defaultextension=".csv", filetypes=[("CSV", "*.csv")])
            if filename:
                try:
                    with open(filename, "w", encoding="utf-8-sig", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
                        writer.writeheader()
                        writer.writerows(records)
                    self.log("数据记录已导出：" + filename)
                except OSError as exc:
                    messagebox.showerror("导出失败", str(exc))
        def export_monthly():
            try:
                reports = export_monthly_workbooks(DATA, records)
                if not reports:
                    messagebox.showinfo("月度表格", "当前没有可提取的检测记录", parent=dialog)
                    return
                summary = "\n".join(f"{path}（{count} 条）" for path, count in reports)
                self.log(f"已生成 {len(reports)} 个月度检测表格")
                messagebox.showinfo("月度表格已生成", summary, parent=dialog)
            except (OSError, ValueError, TypeError) as exc:
                messagebox.showerror("生成失败", str(exc), parent=dialog)
        actions = ttk.Frame(dialog)
        actions.pack(fill="x", padx=10, pady=10)
        ttk.Button(actions, text="生成月度表格", command=export_monthly).pack(side="right")
        ttk.Button(actions, text="导出 CSV", command=export).pack(side="right", padx=6)

    def read_records(self):
        records = []
        path = DATA / "records.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        records.append(json.loads(line))
                    except ValueError:
                        continue
        return records

    def other(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("其他")
        ttk.Button(dialog, text="报警记录", command=lambda: messagebox.showinfo(
            "报警记录", "\n".join(self.alarms[-15:]) or "暂无报警")).pack(padx=30, pady=15)
        ttk.Button(dialog, text="加载离线图片", command=self.load_offline).pack(padx=30, pady=15)
        ttk.Label(dialog, text=f"数据目录：{DATA}").pack(padx=20, pady=15)

    def load_offline(self):
        if self.task or self.plc.connected:
            messagebox.showinfo("离线图片", "请先断开图像源")
            return
        self.source = "file"
        self.source_text.set("离线图片 / 模拟 PLC")
        self.choose_image()

    def recipe_settings_dict(self):
        return {
            "detection": self.config.to_dict(),
            "timeout_ms": self.timeout_ms,
            "delay_s": self.delay_s,
        }

    def persist_active_recipe(self):
        if self.active_recipe_id:
            recipe = self.recipe_store.get(self.active_recipe_id)
            recipe.update(self.recipe_settings_dict())
            recipe["version"] += 1
            self.validate_recipe(recipe)
            self.recipe_store.save(recipe)
        self.save_settings()

    @staticmethod
    def validate_recipe(recipe):
        config = DetectionConfig(**recipe["detection"])
        if config.roi is not None:
            config = replace(config, roi=tuple(config.roi))
        if config.box_corners is not None:
            config = replace(
                config, box_corners=tuple(tuple(point) for point in config.box_corners))
        config.validate()
        timeout = int(recipe.get("timeout_ms", 3000))
        delay = float(recipe.get("delay_s", 0))
        if not 50 <= timeout <= 30000 or not 0 <= delay <= 15:
            raise ValueError("配方中的超时或模拟延时超出范围")
        if not str(recipe.get("name", "")).strip():
            raise ValueError("配方名称不能为空")

    def activate_recipe(self, recipe_id):
        recipe = self.recipe_store.get(recipe_id)
        self.validate_recipe(recipe)
        previous = self.recipe_settings_dict()
        self.apply_settings(recipe)
        try:
            recipe = self.recipe_store.set_active(recipe_id)
        except OSError:
            self.apply_settings(previous)
            raise
        self.active_recipe_id = recipe["id"]
        self.active_recipe_name = recipe["name"]
        self.recipe_text.set(f"配方：{recipe['name']}")
        self.barcode_recipe_error = None
        self.save_settings()
        self.show_roi()
        if hasattr(self, "log_text"):
            self.log(f"当前配方已切换为：{recipe['name']}")
        return recipe

    def settings_dict(self):
        return self.recipe_settings_dict()

    def apply_settings(self, data):
        config = DetectionConfig(**data["detection"])
        if config.roi is not None:
            config = replace(config, roi=tuple(config.roi))
            if len(config.roi) != 4:
                raise ValueError("ROI 需要四个坐标")
        if config.box_corners is not None:
            config = replace(
                config, box_corners=tuple(tuple(point) for point in config.box_corners))
        config.validate()
        timeout, delay = int(data.get("timeout_ms", 3000)), float(data.get("delay_s", 0))
        if not 50 <= timeout <= 30000 or not 0 <= delay <= 15:
            raise ValueError("超时或模拟延时超出范围")
        self.config, self.timeout_ms, self.delay_s = config, timeout, delay
        if "order_no" in data or "product" in data:
            value = data.get("order_no")
            if value is None:
                value = data.get("product", "")
                if value == "说明书有无":
                    value = ""
            self.product = str(value).strip()
            self.refresh_order_display()

    def set_order_number(self, value, save=True):
        value = str(value).strip()
        if len(value) > 128:
            raise ValueError("订单号长度不能超过 128 个字符")
        self.product = value
        self.refresh_order_display()
        self.barcode_recipe_error = None
        match = self.recipe_store.match_barcode(value) if value else None
        if match:
            if match["id"] != self.active_recipe_id:
                self.activate_recipe(match["id"])
            message = f"扫码成功：{value}，配方：{match['name']}"
        elif self.recipe_store.has_barcode_prefixes():
            if value:
                self.barcode_recipe_error = (
                    f"订单号 {value} 未匹配到配方，请检查条码前缀或手动选择配方")
            else:
                self.barcode_recipe_error = "当前配方配置了条码匹配，请先扫描订单条码"
            message = self.barcode_recipe_error
        else:
            message = f"扫码成功：{value}" if value else "当前订单号已清空"
        if save:
            self.save_settings()
        if hasattr(self, "log_text"):
            self.log(message, "error" if self.barcode_recipe_error else "info")
        return message

    def refresh_order_display(self):
        if hasattr(self, "order_text"):
            self.order_text.set(f"订单号：{self.product or '未扫码'}")

    def load_settings(self):
        path = DATA / "settings.json"
        if path.exists():
            try:
                self.apply_settings(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError, KeyError):
                LOGGER.exception("参数文件无效，使用默认值")
        recipes = self.recipe_store.list()
        if not recipes:
            initial = {
                "name": "默认配方",
                **self.recipe_settings_dict(),
                "barcode_prefixes": [],
            }
            recipe = self.recipe_store.save(initial)
            self.recipe_store.set_active(recipe["id"])
        else:
            active_id = self.recipe_store.get_active_id()
            if not any(recipe["id"] == active_id for recipe in recipes):
                active_id = recipes[0]["id"]
                self.recipe_store.set_active(active_id)
        self.activate_recipe(self.recipe_store.get_active_id())
        self.product = ""
        self.refresh_order_display()
        self.barcode_recipe_error = (
            "当前配方配置了条码匹配，请先扫描订单条码"
            if self.recipe_store.has_barcode_prefixes() else None
        )
        self.save_settings()

    def save_settings(self):
        target = DATA / "settings.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.settings_dict(), ensure_ascii=False, indent=2),
                             encoding="utf-8")
        temporary.replace(target)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.stop_timers()
        self.tcp_plc.stop()
        self.plc.connected = False
        self.status_text.set("正在关闭")
        # Cleanup runs after any in-flight SDK call on the same worker.
        self.executor.submit(self.camera.close)
        self.executor.submit(lambda: self.events.put(("shutdown", True, None)))
        self.task = "shutdown"
        self.update_signals()


def main():
    parser = argparse.ArgumentParser(description="海康相机 / 模拟 PLC / 说明书灰度检测")
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.list_cameras:
        camera = HikCamera()
        try:
            devices = camera.enumerate()
            print(json.dumps(devices, ensure_ascii=False, indent=2))
        finally:
            camera.close()
        return
    root = tk.Tk()
    app = InspectionApp(
        root,
        auto_connect=not args.smoke_test,
        auto_listen=not args.smoke_test,
    )
    if args.smoke_test:
        root.after(600, app.close)
    root.mainloop()


if __name__ == "__main__":
    main()
