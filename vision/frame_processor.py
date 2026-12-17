"""OpenCV frame resolution and detection/zone overlay rendering for VigiDrone AI."""

from __future__ import annotations

import json
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import cv2
import numpy as np

from config.settings import PROJECT_ROOT, Settings, get_settings

LOGGER = logging.getLogger("vigidrone.vision.frame_processor")

# BGR colors for OpenCV drawing (restrained enterprise palette)
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "car": (219, 108, 37),         # blue
    "truck": (12, 88, 234),        # burnt orange
    "bus": (180, 95, 12),          # teal-navy
    "person": (68, 68, 239),       # red-coral
    "motorcycle": (168, 85, 247),  # purple
    "bicycle": (168, 85, 247),
    "van": (201, 132, 16),
}
DEFAULT_COLOR_BGR = (100, 116, 139)   # slate
HIGHLIGHT_COLOR_BGR = (0, 200, 255)   # amber highlight


@dataclass
class RenderedFrame:
    """Result of rendering bounding-box and zone overlays for a frame."""

    image_rgb: np.ndarray
    image_found: bool
    image_path: Optional[str]
    relative_image_path: Optional[str]
    width: int
    height: int
    detection_count: int


def to_project_relative_path(path: Path) -> str:
    """Format a path relative to PROJECT_ROOT using POSIX slashes when inside the repo."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def expected_relative_frame_path(sequence_id: str, frame_number: int) -> str:
    """Return the canonical project-relative VisDrone frame path."""
    return f"data/frames/{sequence_id}/{frame_number:07d}.jpg"


def _frame_search_roots(settings: Optional[Settings] = None) -> list[Path]:
    resolved_settings = settings or get_settings()
    roots: list[Path] = [Path(resolved_settings.frames_directory)]
    if resolved_settings.visdrone_frames_dir:
        roots.append(Path(resolved_settings.visdrone_frames_dir))
    return roots


def list_available_frame_images(
    sequence_id: str,
    *,
    settings: Optional[Settings] = None,
) -> list[int]:
    """Discover frame numbers present as JPG/PNG files for a sequence on disk."""
    found: set[int] = set()
    for root in _frame_search_roots(settings):
        seq_dir = root / sequence_id
        if not seq_dir.is_dir():
            continue
        for p in seq_dir.iterdir():
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                stem = p.stem
                if stem.startswith("img"):
                    stem = stem[3:]
                elif stem.startswith("frame_"):
                    stem = stem[6:]
                if stem.isdigit():
                    found.add(int(stem))
    return sorted(found)


def find_frame_image(
    sequence_id: str,
    frame_number: int,
    *,
    settings: Optional[Settings] = None,
    db_media_path: Optional[str] = None,
) -> Optional[Path]:
    """Locate an actual VisDrone frame image file on disk using project-relative roots."""
    if db_media_path:
        raw_p = Path(db_media_path)
        candidate = raw_p if raw_p.is_absolute() else (PROJECT_ROOT / raw_p)
        if candidate.is_file():
            return candidate

    # Strict VisDrone 7-digit JPG filename first, then fallback image extensions/patterns
    filenames = [
        f"{frame_number:07d}.jpg",
        f"{frame_number:07d}.JPG",
        f"{frame_number:07d}.png",
        f"{frame_number:06d}.jpg",
        f"{frame_number:06d}.png",
        f"img{frame_number:07d}.jpg",
        f"frame_{frame_number:06d}.jpg",
        f"{frame_number}.jpg",
        f"{frame_number}.png",
    ]
    for root in _frame_search_roots(settings):
        if not root.exists():
            continue
        seq_dir = root / sequence_id
        if seq_dir.is_dir():
            for name in filenames:
                candidate = seq_dir / name
                if candidate.is_file():
                    return candidate
        for prefix_name in (
            f"{sequence_id}_{frame_number:07d}.jpg",
            f"{sequence_id}_{frame_number:06d}.jpg",
            f"{sequence_id}_{frame_number}.jpg",
        ):
            candidate = root / prefix_name
            if candidate.is_file():
                return candidate
    return None


def load_demo_zone_polygons(settings: Optional[Settings] = None) -> list[dict[str, Any]]:
    """Load configured simulated demo zones from event_config.json."""
    resolved_settings = settings or get_settings()
    zones: list[dict[str, Any]] = []

    if resolved_settings.event_config_path.exists():
        try:
            cfg = json.loads(resolved_settings.event_config_path.read_text(encoding="utf-8"))
            poly = cfg.get("restricted_zone_polygon")
            if poly:
                zones.append(
                    {
                        "name": cfg.get("zone_name", "DEMO_VEHICLE_MONITORING_ZONE"),
                        "coordinate_system": cfg.get("zone_coordinate_system", "normalized_image_coordinates"),
                        "polygon": [(float(pt[0]), float(pt[1])) for pt in poly],
                        "is_simulated": bool(cfg.get("zone_is_simulated", True)),
                    }
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            LOGGER.warning("Unable to parse event_config.json zones: %s", exc)

    return zones


def get_demo_zone_pixel_polygons(
    width: int,
    height: int,
    *,
    settings: Optional[Settings] = None,
) -> list[dict[str, Any]]:
    """Return simulated demo-zone polygons scaled to the given image dimensions."""
    scaled: list[dict[str, Any]] = []
    for zone in load_demo_zone_polygons(settings=settings):
        pts: list[tuple[int, int]] = []
        for x, y in zone["polygon"]:
            if zone["coordinate_system"] == "normalized_image_coordinates":
                pts.append((int(round(x * width)), int(round(y * height))))
            else:
                pts.append((int(round(x)), int(round(y))))
        scaled.append(
            {
                "name": zone["name"],
                "coordinate_system": zone["coordinate_system"],
                "normalized_polygon": zone["polygon"],
                "pixel_polygon": pts,
                "is_simulated": zone["is_simulated"],
            }
        )
    return scaled


def _infer_canvas_size(detections: list[dict[str, Any]]) -> tuple[int, int]:
    max_x = 1280.0
    max_y = 720.0
    for det in detections:
        max_x = max(max_x, float(det.get("bbox_x2", det.get("x2", 0.0))))
        max_y = max(max_y, float(det.get("bbox_y2", det.get("y2", 0.0))))
    width = 1920 if max_x > 1360 else 1280
    height = 1080 if max_y > 760 else 720
    if max_x > 1920:
        width = int(np.ceil(max_x / 64.0) * 64)
    if max_y > 1080:
        height = int(np.ceil(max_y / 64.0) * 64)
    return width, height


def _build_missing_image_canvas(width: int, height: int, sequence_id: str, frame_number: int) -> np.ndarray:
    canvas = np.full((height, width, 3), (248, 245, 241), dtype=np.uint8)
    grid_color = (226, 220, 212)
    step = 160
    for x in range(0, width, step):
        cv2.line(canvas, (x, 0), (x, height), grid_color, 1)
    for y in range(0, height, step):
        cv2.line(canvas, (0, y), (width, y), grid_color, 1)

    cv2.rectangle(canvas, (0, 0), (width, 44), (41, 30, 15), -1)
    banner_text = (
        f"ORIGINAL VISDRONE IMAGE NOT ON DISK ({expected_relative_frame_path(sequence_id, frame_number)}) "
        "- RENDERING STORED DETECTION GEOMETRY ONLY"
    )
    cv2.putText(
        canvas,
        banner_text,
        (16, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_frame_overlay(
    sequence_id: str,
    frame_number: int,
    detections: Iterable[dict[str, Any]],
    *,
    settings: Optional[Settings] = None,
    show_zones: bool = True,
    highlight_track_id: Optional[int] = None,
    db_media_path: Optional[str] = None,
) -> RenderedFrame:
    """Render bounding boxes, track IDs, labels and simulated demo zones over a frame."""
    det_list = [dict(d) for d in detections]
    resolved_settings = settings or get_settings()

    image_path = find_frame_image(
        sequence_id,
        frame_number,
        settings=resolved_settings,
        db_media_path=db_media_path,
    )
    image_found = False
    remote_used = False
    canvas: Optional[np.ndarray] = None
    if image_path is not None:
        loaded = cv2.imread(str(image_path))
        if loaded is not None:
            canvas = loaded
            image_found = True

    remote_url: Optional[str] = None
    if canvas is None and resolved_settings.visdrone_frames_base_url.strip():
        base_url = resolved_settings.visdrone_frames_base_url.strip().rstrip("/")
        remote_url = f"{base_url}/{sequence_id}/{frame_number:07d}.jpg"
        try:
            with urllib.request.urlopen(remote_url, timeout=4.0) as resp:
                raw_bytes = resp.read()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if decoded is not None:
                canvas = decoded
                image_found = True
                remote_used = True
                # Cache locally so subsequent frame hops avoid re-fetching
                try:
                    cache_target = Path(resolved_settings.frames_directory) / sequence_id / f"{frame_number:07d}.jpg"
                    cache_target.parent.mkdir(parents=True, exist_ok=True)
                    cache_target.write_bytes(raw_bytes)
                    image_path = cache_target
                except OSError:
                    pass
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("Remote frame fetch unavailable for %s: %s", remote_url, type(exc).__name__)

    if canvas is None:
        width, height = _infer_canvas_size(det_list)
        canvas = _build_missing_image_canvas(width, height, sequence_id, frame_number)
    else:
        height, width = canvas.shape[:2]

    # Scale annotation typography/thickness proportionally to actual image dimensions
    font_scale = max(0.38, min(0.75, width / 1800.0))
    box_thickness = max(1, min(4, int(round(width / 640.0))))
    label_thickness = 1 if width < 1400 else 2

    # Draw simulated demo zone overlay if requested
    if show_zones:
        for zone in get_demo_zone_pixel_polygons(width, height, settings=resolved_settings):
            pts = zone["pixel_polygon"]
            if len(pts) >= 3:
                poly_arr = np.array([pts], dtype=np.int32)
                overlay = canvas.copy()
                cv2.fillPoly(overlay, poly_arr, (235, 195, 150))
                cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)
                cv2.polylines(canvas, poly_arr, isClosed=True, color=(216, 110, 29), thickness=box_thickness)
                label_pt = (max(4, pts[0][0] + 6), max(pts[0][1] - 8, 24))
                cv2.putText(
                    canvas,
                    f"SIMULATED DEMO ZONE: {zone['name']}",
                    label_pt,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (180, 75, 15),
                    label_thickness,
                    cv2.LINE_AA,
                )

    # Draw detections clamped cleanly to actual image bounds
    for det in det_list:
        x1 = max(0, min(width - 1, int(round(float(det.get("bbox_x1", det.get("x1", 0.0)))))))
        y1 = max(0, min(height - 1, int(round(float(det.get("bbox_y1", det.get("y1", 0.0)))))))
        x2 = max(x1, min(width - 1, int(round(float(det.get("bbox_x2", det.get("x2", 0.0)))))))
        y2 = max(y1, min(height - 1, int(round(float(det.get("bbox_y2", det.get("y2", 0.0)))))))
        obj_class = str(det.get("object_class", "object"))
        conf = det.get("confidence")
        track_id = det.get("track_id")

        is_highlighted = highlight_track_id is not None and track_id == highlight_track_id
        color = HIGHLIGHT_COLOR_BGR if is_highlighted else CLASS_COLORS_BGR.get(obj_class.lower(), DEFAULT_COLOR_BGR)
        thickness = box_thickness + 1 if is_highlighted else box_thickness
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        parts = []
        if track_id is not None:
            parts.append(f"#{track_id}")
        parts.append(obj_class)
        if conf is not None:
            parts.append(f"{float(conf):.2f}")
        label = " ".join(parts)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        pad_x = 6
        pad_y = 6
        label_y = max(y1, th + pad_y + 2)
        label_x2 = min(width - 1, x1 + tw + pad_x)
        cv2.rectangle(canvas, (x1, max(0, label_y - th - pad_y)), (label_x2, label_y), color, -1)
        text_color = (15, 23, 42) if is_highlighted else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, label_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            1,
            cv2.LINE_AA,
        )

    image_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    rel_path = to_project_relative_path(image_path) if image_path else (remote_url if remote_used else None)
    return RenderedFrame(
        image_rgb=image_rgb,
        image_found=image_found,
        image_path=str(image_path) if image_path else (remote_url if remote_used else None),
        relative_image_path=rel_path,
        width=width,
        height=height,
        detection_count=len(det_list),
    )


def encode_png_bytes(image_rgb: np.ndarray) -> bytes:
    """Encode an RGB numpy image to PNG bytes."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode frame overlay as PNG")
    return buf.tobytes()
