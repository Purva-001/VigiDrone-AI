# VigiDrone AI notebooks

Google Colab will run pretrained YOLO11n with ByteTrack on GPU and export artifacts for this application.

Planned exports:

- `detections.jsonl`
- `detections.csv`
- `processing_summary.json`
- `annotated_preview.mp4`
- `annotated_frames/`

Copy exports into `data/detections/` and `data/frames/`. The Streamlit app does not require Colab to stay running.

Do not upload model weights or large videos into git.

The Colab notebook itself is added in a later stage.
