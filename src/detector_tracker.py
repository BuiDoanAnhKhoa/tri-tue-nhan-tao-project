"""Detect and track vehicles with YOLO11n + ByteTrack and export normalized CSV."""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO
from .camera_io import read_video


def export(video, weights, output, device="cpu", conf=0.1, progress_cb=None):
    model = YOLO(str(weights))
    names = {"car", "truck", "bus", "bicycle", "motor", "motorcycle"}
    classes = [i for i, name in model.names.items() if name in names]

    # Estimate total frames for progress reporting
    import cv2
    cap = cv2.VideoCapture(str(video))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    with Path(output).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("frame_id,timestamp_s,track_id,class,x1,y1,x2,y2,confidence".split(","))
        for index, seconds, frame in read_video(video):
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=float(conf),
                classes=classes,
                device=device,
                verbose=False,
            )[0]
            boxes = result.boxes.cpu()
            if boxes.id is not None:
                for identity, cls, xyxy, score in zip(boxes.id, boxes.cls, boxes.xyxy, boxes.conf):
                    name = model.names[int(cls)]
                    writer.writerow([
                        index,
                        f"{seconds:.4f}",
                        int(identity),
                        "motor" if name == "motorcycle" else name,
                        *[f"{v:.2f}" for v in xyxy.tolist()],
                        f"{float(score):.4f}",
                    ])
            if progress_cb and total_frames > 0 and (index % 3 == 0 or index + 1 == total_frames):
                progress_cb(index + 1, total_frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("weights")
    parser.add_argument("output")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.1)
    export(**vars(parser.parse_args()))
