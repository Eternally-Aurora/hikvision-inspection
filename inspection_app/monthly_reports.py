from collections import defaultdict
import calendar
from datetime import datetime
import json
from pathlib import Path

import cv2
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


HEADERS = (
    "拍摄时间", "订单号", "配方", "检测结果", "检测方式", "检测比例",
    "平均灰度", "笔画块数", "耗时(ms)", "任务号", "图像源", "帧号",
    "原图路径", "检测参数",
)


def _month_dir(data_dir, captured_at):
    return Path(data_dir) / "captures" / captured_at.strftime("%Y-%m")


def save_detection_images(data_dir, captured_at, job, verdict, image, annotated=None, mask=None):
    if verdict != "NG":
        return {}
    folder = _month_dir(data_dir, captured_at)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{captured_at:%Y-%m-%d_%H-%M-%S}_{job:06d}_{verdict}"
    candidate = stem
    duplicate = 1
    while (folder / f"{candidate}_raw.jpg").exists():
        duplicate += 1
        candidate = f"{stem}_{duplicate:02d}"

    path = folder / f"{candidate}_raw.jpg"
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 40])
    if not ok:
        raise OSError("JPG 编码失败")
    encoded.tofile(str(path))
    return {"image": str(path)}


def three_months_before(now=None):
    now = now or datetime.now()
    month_index = now.year * 12 + now.month - 1 - 3
    year, zero_based_month = divmod(month_index, 12)
    month = zero_based_month + 1
    day = min(now.day, calendar.monthrange(year, month)[1])
    return now.replace(year=year, month=month, day=day)


def purge_expired_images(data_dir, now=None):
    captures = Path(data_dir) / "captures"
    if not captures.exists():
        return 0
    cutoff = three_months_before(now).timestamp()
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    deleted = 0
    for path in captures.rglob("*"):
        if (path.is_file() and path.suffix.lower() in image_extensions
                and path.stat().st_mtime < cutoff):
            path.unlink()
            deleted += 1
    return deleted


def _record_datetime(record):
    value = datetime.fromisoformat(record["time"])
    if value.tzinfo is not None:
        value = value.astimezone().replace(tzinfo=None)
    return value


def _record_row(record, timestamp):
    config = record.get("config", {})
    return (
        timestamp,
        record.get("order_no", record.get("product", "")),
        record.get("recipe_name", ""),
        record.get("result", ""),
        "文字特征" if config.get("method") == "text" else "灰度面积",
        record.get("ratio", 0),
        record.get("mean_gray", 0),
        record.get("components", 0),
        record.get("elapsed_ms", 0),
        record.get("job", ""),
        record.get("source", ""),
        record.get("frame", ""),
        record.get("image", ""),
        json.dumps(config, ensure_ascii=False, separators=(",", ":")),
    )


def export_monthly_workbooks(data_dir, records):
    grouped = defaultdict(list)
    for record in records:
        try:
            timestamp = _record_datetime(record)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("检测记录中存在无效拍摄时间，未生成月度表格") from exc
        grouped[timestamp.strftime("%Y-%m")].append((timestamp, record))

    output = []
    for month, monthly_records in sorted(grouped.items()):
        folder = Path(data_dir) / "captures" / month
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{month}.xlsx"
        temporary = folder / f"{month}.tmp.xlsx"
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "检测记录"
        sheet.append(HEADERS)
        for timestamp, record in sorted(monthly_records, key=lambda item: item[0]):
            sheet.append(_record_row(record, timestamp))

        header_fill = PatternFill("solid", fgColor="DCEAF3")
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="203040")
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 24
        widths = (22, 22, 20, 14, 16, 14, 14, 12, 14, 12, 18, 18, 48, 60)
        for index, width in enumerate(widths, 1):
            sheet.column_dimensions[get_column_letter(index)].width = width
        for row in sheet.iter_rows(min_row=2):
            row[0].number_format = "yyyy-mm-dd hh:mm:ss.000"
            row[5].number_format = "0.00%"
            for cell in row:
                cell.alignment = Alignment(vertical="center")

        workbook.save(temporary)
        temporary.replace(target)
        output.append((str(target), len(monthly_records)))
    return output
