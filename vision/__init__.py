"""Computer-vision input loaders, importers and overlay utilities for VigiDrone AI."""

from vision.detection_loader import iter_detection_csv, iter_detection_jsonl
from vision.event_loader import iter_event_json, iter_event_jsonl
from vision.frame_processor import RenderedFrame, encode_png_bytes, find_frame_image, render_frame_overlay
from vision.importer import import_all_defaults, import_detections, import_events, import_processing_summary

__all__ = [
    "RenderedFrame",
    "encode_png_bytes",
    "find_frame_image",
    "import_all_defaults",
    "import_detections",
    "import_events",
    "import_processing_summary",
    "iter_detection_csv",
    "iter_detection_jsonl",
    "iter_event_json",
    "iter_event_jsonl",
    "render_frame_overlay",
]
