#!/usr/bin/env python3
import argparse
import glob
import gzip
import json
from pathlib import Path
from typing import Any, AnyStr, Dict, List, NewType

import cv2
import numpy as np
import tqdm
from loguru import logger
from numpy.typing import NDArray
from pydantic import BaseModel, ValidationError

DataFrame = NewType("DataFrame", Dict[AnyStr, Any])


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class TrackedObject(BaseModel):
    tracker_id: int
    text: List[str] | str
    label: str
    shouldUpload: bool
    visible: bool
    x: float
    y: float
    width: float
    height: float
    confidence: float
    embedding: List[float]
    boundingBoxHistory: List[BoundingBox]


class TrackedObjects(BaseModel):
    data: List[TrackedObject]


def read_gzipped_json(json_gz_path: Path) -> List[DataFrame]:
    """Reads a .json.gz file and returns the list of frame metadata."""
    with gzip.open(json_gz_path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("frames", [])


def get_detection_component_objects(data_frame: DataFrame) -> Any | None:
    """Finds the object detection data within a single frame's metadata."""
    for key in data_frame:
        if "ObjectDetectionComponent" in key:
            return data_frame[key]
    return None


def draw_detections(frame: NDArray, detection_data: DataFrame) -> None:
    """Draws bounding boxes and labels on a given frame."""
    if not (detection_data and detection_data.get("data")):
        return

    img_h, img_w, _ = frame.shape
    try:
        objects = TrackedObjects(data=detection_data["data"])
        for obj in objects.data:
            # normalized coordinates -> pixel coordinates
            x1 = int(obj.x * img_w)
            y1 = int(obj.y * img_h)
            x2 = int((obj.x + obj.width) * img_w)
            y2 = int((obj.y + obj.height) * img_h)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"ID: {obj.tracker_id} ({obj.label})"
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
    except ValidationError as e:
        logger.warning(f"Skipping detections in a frame due to validation error: {e}")


def main(opts):
    input_dir = Path(opts.folder)
    json_gz_pths = sorted(input_dir.glob("*_segment.json.gz"))
    assert (
        len(json_gz_pths) > 0
    ), f"Could not find any *_segment.json.gz files in: {opts.folder}"

    video_writer = None

    for json_gz_path in tqdm.tqdm(json_gz_pths, desc="Processing Segments"):
        # derive the video file path from the JSON path
        # "12345_segment.json.gz" -> "12345s.ts"
        base_ts = json_gz_path.name.split("_")[0]
        video_path = input_dir / f"{base_ts}s.ts"

        if not video_path.exists():
            logger.warning(
                f"Could not find matching video file {video_path} for {json_gz_path}. Skipping segment."
            )
            continue

        metadata_frames = read_gzipped_json(json_gz_path)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Failed to open video file: {video_path}")
            continue

        metadata_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if metadata_idx >= len(metadata_frames):
                logger.warning(
                    "Video has more frames than metadata. Stopping processing for this segment."
                )
                break

            if video_writer is None and opts.output_video:
                h, w, _ = frame.shape
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(
                    opts.output_video, fourcc, cap.get(cv2.CAP_PROP_FPS), (w, h)
                )
                logger.info(
                    f"Saving replay to {opts.output_video} with resolution {w}x{h}"
                )

            data_frame = metadata_frames[metadata_idx]
            detection_data = get_detection_component_objects(data_frame)

            draw_detections(frame, detection_data)

            cv2.imshow("Replay", frame)
            if video_writer:
                video_writer.write(frame)

            metadata_idx += 1

            if cv2.waitKey(30) & 0xFF == ord("q"):
                opts.quit = True
                break

        cap.release()
        if getattr(opts, "quit", False):
            break

    if video_writer:
        video_writer.release()
    cv2.destroyAllWindows()
    logger.info("Replay finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create a visual replay from segmented video and JSON.GZ data."
    )
    parser.add_argument(
        "--folder",
        required=True,
        help="Path to folder containing .ts and .json.gz files.",
    )
    parser.add_argument(
        "--output-video",
        type=str,
        help="Optional. Path to save the replay as an MP4 video file (e.g., replay.mp4).",
    )
    opts = parser.parse_args()
    main(opts)
