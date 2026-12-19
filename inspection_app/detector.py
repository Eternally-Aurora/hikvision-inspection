from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectionConfig:
    threshold: int = 160
    polarity: str = "bright"
    min_ratio: float = 0.05
    max_ratio: float = 0.85
    roi: tuple[int, int, int, int] | None = None
    method: str = "gray"
    text_block: int = 31
    text_offset: int = 8
    min_components: int = 12
    box_corners: tuple[tuple[int, int], ...] | None = None
    max_tilt_degrees: float = 15.0
    position_tolerance_px: float = 5.0

    def validate(self):
        if self.method not in ("gray", "text"):
            raise ValueError("未知的检测方式")
        if type(self.threshold) is not int or not 0 <= self.threshold <= 255:
            raise ValueError("灰度阈值必须在 0 到 255 之间")
        if self.polarity not in ("bright", "dark"):
            raise ValueError("未知的分割极性")
        if not 0 < self.min_ratio <= self.max_ratio <= 1:
            raise ValueError("面积比例必须满足 0 < 下限 <= 上限 <= 100%")
        if self.roi is not None:
            if (len(self.roi) != 4 or any(type(v) is not int for v in self.roi)
                    or min(self.roi[:2]) < 0 or min(self.roi[2:]) <= 0):
                raise ValueError("ROI 应为四个整数 x,y,w,h，坐标非负，宽高大于零")
        if self.box_corners is not None:
            if (len(self.box_corners) != 4
                    or any(len(point) != 2 or any(type(v) is not int for v in point)
                           for point in self.box_corners)
                    or min(v for point in self.box_corners for v in point) < 0):
                raise ValueError("箱口四角必须按左上、右上、右下、左下输入四组非负整数")
            corners = np.asarray(self.box_corners, dtype=np.float32)
            if not cv2.isContourConvex(corners.reshape(-1, 1, 2)):
                raise ValueError("箱口四角顺序错误或不能组成凸四边形")
            if abs(cv2.contourArea(corners)) < 1000:
                raise ValueError("箱口标定区域过小")
        if not 0 < self.max_tilt_degrees <= 45:
            raise ValueError("最大倾斜角必须大于 0 且不超过 45 度")
        if not 0 <= self.position_tolerance_px <= 50:
            raise ValueError("位置容差必须在 0 到 50 像素之间")
        if type(self.text_block) is not int or not 3 <= self.text_block <= 101 or self.text_block % 2 == 0:
            raise ValueError("文字邻域必须为 3 到 101 的奇数")
        if type(self.text_offset) is not int or not 1 <= self.text_offset <= 40:
            raise ValueError("文字对比阈值必须在 1 到 40 之间")
        if type(self.min_components) is not int or not 1 <= self.min_components <= 1000:
            raise ValueError("最少笔画块数必须在 1 到 1000 之间")

    def to_dict(self):
        return asdict(self)


@dataclass
class DetectionResult:
    go: bool
    ratio: float
    mean_gray: float
    annotated: np.ndarray
    mask: np.ndarray
    roi: tuple[int, int, int, int]
    components: int = 0
    geometry_ok: bool | None = None
    paper_angle: float | None = None
    paper_contour: np.ndarray | None = None
    box_corners: tuple[tuple[int, int], ...] | None = None


def text_mask(region, config):
    height, width = region.shape
    if min(height, width) < 32:
        raise ValueError("文字检测区域过小，请框选一块完整的文字区域")
    scale = min(1.0, 1000 / max(height, width))
    working = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    filtered = cv2.GaussianBlur(working, (3, 3), 0)
    background = cv2.GaussianBlur(filtered, (0, 0), max(1, config.text_block / 2))
    contrast = background.astype(np.int16) - filtered.astype(np.int16)
    binary = np.where(contrast >= config.text_offset, 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    mask = np.zeros_like(binary)
    accepted = []
    h, w = binary.shape
    for index in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[index])
        if (4 <= area <= w * h * 0.04
                and bw <= w * 0.35 and bh <= h * 0.85):
            accepted.append(index)
    if accepted:
        lookup = np.zeros(count, dtype=np.uint8)
        lookup[accepted] = 255
        mask = lookup[labels]
    ratio = cv2.countNonZero(mask) / mask.size
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST), ratio, len(accepted)


def detect_paper_geometry(gray, corners, max_tilt_degrees, tolerance_px):
    """Find the paper contour and test it against a perspective-calibrated box mouth."""
    image_h, image_w = gray.shape
    polygon = np.asarray(corners, dtype=np.float32)
    if np.any(polygon[:, 0] >= image_w) or np.any(polygon[:, 1] >= image_h):
        raise ValueError("箱口四角超出当前图像")

    box_width = max(
        np.linalg.norm(polygon[1] - polygon[0]),
        np.linalg.norm(polygon[2] - polygon[3]),
    )
    box_height = max(
        np.linalg.norm(polygon[3] - polygon[0]),
        np.linalg.norm(polygon[2] - polygon[1]),
    )
    if min(box_width, box_height) < 32:
        raise ValueError("箱口标定尺寸过小")

    margin_x, margin_y = box_width * 0.20, box_height * 0.20
    left = max(0, int(np.floor(polygon[:, 0].min() - margin_x)))
    top = max(0, int(np.floor(polygon[:, 1].min() - margin_y)))
    right = min(image_w, int(np.ceil(polygon[:, 0].max() + margin_x)))
    bottom = min(image_h, int(np.ceil(polygon[:, 1].max() + margin_y)))
    search = gray[top:bottom, left:right]

    blur = cv2.GaussianBlur(search, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_size = max(3, int(round(min(box_width, box_height) * 0.012)) | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    box_area = abs(cv2.contourArea(polygon))
    min_paper_area = box_area * 0.025
    candidates = []
    polygon_local = polygon - np.array([left, top], dtype=np.float32)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_paper_area or area > box_area * 1.25:
            continue
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        if min(rw, rh) < min(box_width, box_height) * 0.08:
            continue
        if max(rw, rh) / max(1.0, min(rw, rh)) > 8:
            continue
        center_x, center_y = rect[0]
        if cv2.pointPolygonTest(
                polygon_local, (float(center_x), float(center_y)), False) < 0:
            continue
        rect_area = max(1.0, rw * rh)
        rectangularity = min(1.0, area / rect_area)
        candidates.append((area * rectangularity, contour, rect))

    if not candidates:
        return False, None, None

    _, contour, rect = max(candidates, key=lambda item: item[0])
    local_points = contour.reshape(-1, 2).astype(np.float32)
    frame_points = local_points + np.array([left, top], dtype=np.float32)
    outside_distances = [
        cv2.pointPolygonTest(
            polygon.reshape(-1, 1, 2),
            (float(point[0]), float(point[1])),
            True,
        )
        for point in frame_points
    ]
    overflow = any(distance < -tolerance_px for distance in outside_distances)

    # Rectify the calibrated box plane, then compare the paper's nearest edge
    # against the box's horizontal/vertical axes.
    target_w, target_h = max(64, round(box_width)), max(64, round(box_height))
    destination = np.asarray(
        ((0, 0), (target_w - 1, 0), (target_w - 1, target_h - 1), (0, target_h - 1)),
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(polygon, destination)
    # Perspective matrices produce homogeneous coordinates; divide by W before
    # treating the result as ordinary (x, y) points.
    rect_points = cv2.perspectiveTransform(frame_points.reshape(1, -1, 2), transform)[0]
    rect_box = cv2.minAreaRect(rect_points.reshape(-1, 1, 2))
    rect_w, rect_h = rect_box[1]
    angle = float(rect_box[2])
    if rect_w < rect_h:
        angle += 90.0
    angle = (angle + 90.0) % 180.0 - 90.0
    tilt = min(abs(angle), abs(90.0 - abs(angle)))

    contour_int = np.round(frame_points).astype(np.int32).reshape(-1, 1, 2)
    geometry_ok = not overflow and tilt <= max_tilt_degrees
    return geometry_ok, tilt, contour_int


def inspect(image, config):
    config.validate()
    if image is None or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("图像必须是非空的 8 位图像")
    if image.ndim == 2:
        gray = image
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        annotated = image.copy()
    else:
        raise ValueError("仅支持灰度图和 BGR 彩色图")

    height, width = gray.shape
    x, y, w, h = config.roi or (0, 0, width, height)
    if any(not isinstance(v, int) for v in (x, y, w, h)):
        raise ValueError("检测区域坐标必须是整数")
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        raise ValueError("检测区域超出当前图像，请重新设置")

    region = gray[y:y + h, x:x + w]
    components = 0
    geometry_ok = None
    paper_angle = None
    paper_contour = None
    if config.method == "text":
        if config.roi is None:
            raise ValueError("文字检测需要先采图预览，再框选箱内说明书文字区域")
        mask, ratio, components = text_mask(region, config)
        overlay = annotated[y:y + h, x:x + w]
        overlay[mask > 0] = (0, 200, 255)
    else:
        # 🔥 灰度模式极限优化：去掉高斯模糊
        mode = cv2.THRESH_BINARY if config.polarity == "bright" else cv2.THRESH_BINARY_INV
        _, mask = cv2.threshold(region, config.threshold, 255, mode)  # 直接阈值，不滤波
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        area = 0
        if count > 1:
            selected = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            area = int(stats[selected, cv2.CC_STAT_AREA])
            bx, by, bw, bh = (int(v) for v in stats[selected, :4])
            cv2.rectangle(annotated, (x + bx, y + by),
                          (x + bx + bw - 1, y + by + bh - 1), (0, 200, 255), 2)
        ratio = area / (w * h)
    go = config.min_ratio <= ratio <= config.max_ratio
    if config.method == "text":
        go = go and components >= config.min_components
    if config.box_corners is not None:
        geometry_ok, paper_angle, paper_contour = detect_paper_geometry(
            gray, config.box_corners, config.max_tilt_degrees,
            config.position_tolerance_px)
        go = go and geometry_ok
        cv2.polylines(
            annotated,
            [np.asarray(config.box_corners, dtype=np.int32).reshape(-1, 1, 2)],
            True, (0, 180, 255) if not geometry_ok else (0, 255, 0), 2)
        if paper_contour is not None:
            cv2.polylines(annotated, [paper_contour], True, (255, 180, 0), 2)
    color = (55, 170, 35) if go else (45, 45, 220)
    # Draw overlays after analysis so they cannot contaminate the threshold.
    cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), color, 2)
    cv2.putText(annotated, f"{'GO' if go else 'NG'}  {ratio:.1%}",
                (max(5, x), max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return DetectionResult(
        go, ratio, float(region.mean()), annotated, mask, (x, y, w, h),
        components, geometry_ok, paper_angle, paper_contour,
        config.box_corners,
    )
