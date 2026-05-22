#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import re
import struct
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw
from google.protobuf.message import DecodeError
from tensorboardX.proto.event_pb2 import Event


CHART_SIZE = (1000, 600)
CHART_BG = (255, 255, 255)
AXIS = (80, 80, 80)
GRID = (225, 225, 225)
BLUE = (31, 119, 180)
ORANGE = (255, 127, 14)
TEXT = (30, 30, 30)


def _safe_tag(tag: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", tag.strip()).strip("._-")
    return safe or "untagged"


def _event_files(summary_dir: Path) -> list[Path]:
    return sorted(
        summary_dir.rglob("events.out.tfevents.*"),
        key=lambda path: (path.stat().st_mtime, str(path)),
    )


def _iter_events(event_path: Path):
    with event_path.open("rb") as file:
        while True:
            header = file.read(8)
            if not header:
                break
            if len(header) != 8:
                break
            size = struct.unpack("<Q", header)[0]
            file.read(4)
            payload = file.read(size)
            file.read(4)
            if len(payload) != size:
                break
            event = Event()
            try:
                event.ParseFromString(payload)
            except DecodeError:
                continue
            yield event


def _save_image(image: Image.Image, path: Path, image_format: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image_format == "jpg":
        image = image.convert("RGB")
        image.save(path, quality=95)
    else:
        image.save(path)


def _export_encoded_image(
    encoded: bytes,
    output_dir: Path,
    tag: str,
    step: int,
    index: int,
    image_format: str,
) -> bool:
    if not encoded:
        return False
    try:
        with Image.open(BytesIO(encoded)) as image:
            if getattr(image, "is_animated", False):
                image.seek(0)
            image.load()
            exported = image.copy()
    except OSError:
        return False

    ext = "jpg" if image_format == "jpg" else "png"
    path = (
        output_dir
        / "images"
        / _safe_tag(tag)
        / f"step_{int(step):010d}_{index:03d}.{ext}"
    )
    _save_image(exported, path, image_format)
    return True


def _finite_points(points: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    return [(step, wall_time, value) for step, wall_time, value in points if math.isfinite(value)]


def _value_range(values: list[float]) -> tuple[float, float]:
    low = min(values)
    high = max(values)
    if low == high:
        delta = abs(low) * 0.05 or 1.0
        return low - delta, high + delta
    pad = (high - low) * 0.05
    return low - pad, high + pad


def _format_num(value: float) -> str:
    if abs(value) >= 1000 or (value and abs(value) < 0.01):
        return f"{value:.2e}"
    return f"{value:.4g}"


def _draw_base(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw, tuple[int, int, int, int]]:
    image = Image.new("RGB", CHART_SIZE, CHART_BG)
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = 85, 58, CHART_SIZE[0] - 35, CHART_SIZE[1] - 78
    draw.rectangle((left, top, right, bottom), outline=AXIS)
    draw.text((left, 22), title[:140], fill=TEXT)
    return image, draw, (left, top, right, bottom)


def _save_scalar_plot(
    tag: str,
    points: list[tuple[int, float, float]],
    output_dir: Path,
    image_format: str,
) -> bool:
    points = sorted(_finite_points(points), key=lambda item: (item[0], item[1]))
    if not points:
        return False

    xs = [point[0] for point in points]
    ys = [point[2] for point in points]
    x_min, x_max = min(xs), max(xs)
    if x_min == x_max:
        x_min -= 1
        x_max += 1
    y_min, y_max = _value_range(ys)

    image, draw, bounds = _draw_base(f"scalar/{tag}")
    left, top, right, bottom = bounds
    width = right - left
    height = bottom - top

    for i in range(6):
        y = bottom - int(height * i / 5)
        value = y_min + (y_max - y_min) * i / 5
        draw.line((left, y, right, y), fill=GRID)
        draw.text((8, y - 7), _format_num(value), fill=TEXT)

    for i in range(6):
        x = left + int(width * i / 5)
        step = x_min + (x_max - x_min) * i / 5
        draw.line((x, top, x, bottom), fill=GRID)
        draw.text((x - 18, bottom + 12), str(int(step)), fill=TEXT)

    coords = []
    for step, _, value in points:
        x = left + int((step - x_min) / (x_max - x_min) * width)
        y = bottom - int((value - y_min) / (y_max - y_min) * height)
        coords.append((x, y))
    if len(coords) == 1:
        x, y = coords[0]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=BLUE)
    else:
        draw.line(coords, fill=BLUE, width=2)

    ext = "jpg" if image_format == "jpg" else "png"
    _save_image(image, output_dir / "scalars" / f"{_safe_tag(tag)}.{ext}", image_format)
    return True


def _save_histogram_plot(
    tag: str,
    step: int,
    buckets: list[float],
    limits: list[float],
    output_dir: Path,
    image_format: str,
) -> bool:
    if not buckets or not limits:
        return False
    pairs = [
        (limit, count)
        for limit, count in zip(limits, buckets, strict=False)
        if math.isfinite(count)
    ]
    if not pairs:
        return False

    max_count = max(count for _, count in pairs) or 1.0
    image, draw, bounds = _draw_base(f"histogram/{tag} step={step}")
    left, top, right, bottom = bounds
    width = right - left
    height = bottom - top
    bar_width = max(1, width // len(pairs))

    for i in range(6):
        y = bottom - int(height * i / 5)
        value = max_count * i / 5
        draw.line((left, y, right, y), fill=GRID)
        draw.text((8, y - 7), _format_num(value), fill=TEXT)

    for index, (_, count) in enumerate(pairs):
        x0 = left + index * bar_width
        x1 = min(right, x0 + bar_width - 1)
        y0 = bottom - int(count / max_count * height)
        draw.rectangle((x0, y0, x1, bottom), fill=ORANGE)

    draw.text((left, bottom + 12), _format_num(pairs[0][0]), fill=TEXT)
    draw.text((right - 80, bottom + 12), _format_num(pairs[-1][0]), fill=TEXT)

    ext = "jpg" if image_format == "jpg" else "png"
    path = output_dir / "histograms" / _safe_tag(tag) / f"step_{int(step):010d}.{ext}"
    _save_image(image, path, image_format)
    return True


def export_tensorboard_images(
    summary_dir: str | Path,
    output_dir: str | Path,
    image_format: str = "png",
) -> dict[str, int]:
    summary_dir = Path(summary_dir)
    output_dir = Path(output_dir)
    image_format = image_format.lower()
    if image_format not in {"png", "jpg"}:
        raise ValueError("image_format must be png or jpg")

    scalars: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    histograms: dict[str, list[tuple[int, list[float], list[float]]]] = defaultdict(list)
    image_seen: dict[tuple[str, int], int] = defaultdict(int)
    counts = {
        "event_files": 0,
        "images": 0,
        "scalar_plots": 0,
        "histogram_plots": 0,
    }

    files = _event_files(summary_dir)
    counts["event_files"] = len(files)
    output_dir.mkdir(parents=True, exist_ok=True)

    for event_file in files:
        for event in _iter_events(event_file):
            if not event.HasField("summary"):
                continue
            for value in event.summary.value:
                kind = value.WhichOneof("value")
                if kind == "simple_value":
                    scalars[value.tag].append(
                        (int(event.step), float(event.wall_time), float(value.simple_value))
                    )
                elif kind == "histo":
                    histograms[value.tag].append(
                        (
                            int(event.step),
                            [float(item) for item in value.histo.bucket],
                            [float(item) for item in value.histo.bucket_limit],
                        )
                    )
                elif kind == "image":
                    key = (value.tag, int(event.step))
                    image_seen[key] += 1
                    if _export_encoded_image(
                        value.image.encoded_image_string,
                        output_dir,
                        value.tag,
                        int(event.step),
                        image_seen[key],
                        image_format,
                    ):
                        counts["images"] += 1

    for tag, points in scalars.items():
        if _save_scalar_plot(tag, points, output_dir, image_format):
            counts["scalar_plots"] += 1

    for tag, items in histograms.items():
        for step, buckets, limits in items:
            if _save_histogram_plot(tag, step, buckets, limits, output_dir, image_format):
                counts["histogram_plots"] += 1

    return counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary_dir", help="TensorBoard summary directory")
    parser.add_argument("output_dir", help="PNG/JPG export directory")
    parser.add_argument("--format", choices=["png", "jpg"], default="png")
    args = parser.parse_args()

    counts = export_tensorboard_images(args.summary_dir, args.output_dir, args.format)
    print(
        "Exported TensorBoard images: "
        f"event_files={counts['event_files']} "
        f"images={counts['images']} "
        f"scalar_plots={counts['scalar_plots']} "
        f"histogram_plots={counts['histogram_plots']} "
        f"output={args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
