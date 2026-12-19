"""Capture only this application's window for manual layout verification."""
import json
from pathlib import Path
import sys
import tempfile
import time
import tkinter as tk

from PIL import ImageGrab
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main
from detector import DetectionConfig


def run():
    output = Path(__file__).resolve().parents[1] / "screenshots"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        main.DATA = Path(temporary)
        root = tk.Tk()
        app = main.InspectionApp(root)
        app.source = "file"
        app.source_text.set("离线图片 / 模拟 PLC")
        app.config = DetectionConfig(threshold=150, min_ratio=0.1, max_ratio=0.8,
                                     roi=(70, 60, 500, 330))
        sample = np.full((480, 640, 3), 65, dtype=np.uint8)
        sample[135:335, 220:420] = 225
        app.offline_image = sample
        app.auto_ack.set(False)
        app.connect()
        app.pulse()

        def wait(condition):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                root.update()
                if condition():
                    return
                time.sleep(0.02)
            raise RuntimeError("UI verification timed out")

        wait(lambda: app.plc.done and not app.plc.trigger)
        results = []
        try:
            for width, height in ((1440, 900), (1000, 700)):
                root.geometry(f"{width}x{height}+10+10")
                root.update()
                root.after(150, lambda: None)
                time.sleep(0.2)
                root.update()
                assert app.original.winfo_width() > 350
                assert app.result_panel.winfo_width() > 350
                assert app.result_label.winfo_width() < app.result_panel.winfo_width()
                assert app.result_label.winfo_height() < app.result_panel.winfo_height()
                assert app.log_text.winfo_height() >= 120
                assert app.original.winfo_y() + app.original.winfo_height() <= (
                    app.original.master.winfo_height() + 1)
                screenshot = ImageGrab.grab(window=root.winfo_id())
                target = output / f"layout_{width}x{height}.png"
                screenshot.save(target)
                results.append({"size": [width, height],
                                "log_height": app.log_text.winfo_height(),
                                "screenshot": str(target)})
            print(json.dumps(results, ensure_ascii=False, indent=2))
        finally:
            app.close()
            wait(lambda: app.closed)


if __name__ == "__main__":
    run()
