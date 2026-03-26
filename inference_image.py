from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = "modelS_person_detection/weights/person_model_s_v1.pt"
INPUT_DIR = "modelS_person_detection/test_images"
OUTPUT_DIR = "modelS_person_detection/output"

CONF_THRESHOLD = 0.25
BOX_COLOR = (0, 255, 0)
BOX_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

# Ativa o processamento com dois modelos e salva mosaico comparativo
DUAL_MODEL_MODE = True
MODEL_PATH_2 = "modelS_person_detection/weights/person_model_s_v2.pt"
MODEL_2_BOX_COLOR = (0, 0, 255)


def draw_boxes(image, result, class_names, box_color=BOX_COLOR):
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_name = class_names[int(box.cls[0])]
        label = f"{cls_name} {conf:.0%}"

        cv2.rectangle(image, (x1, y1), (x2, y2), box_color, BOX_THICKNESS)

        (text_w, text_h), baseline = cv2.getTextSize(
            label, FONT, FONT_SCALE, FONT_THICKNESS
        )
        cv2.rectangle(
            image, (x1, y1 - text_h - baseline - 4), (x1 + text_w, y1), box_color, -1
        )
        cv2.putText(
            image,
            label,
            (x1, y1 - baseline - 2),
            FONT,
            FONT_SCALE,
            (0, 0, 0),
            FONT_THICKNESS,
        )


def add_label_banner(image, text):
    banner_h = 30
    banner = np.zeros((banner_h, image.shape[1], 3), dtype=np.uint8)
    cv2.putText(banner, text, (8, 22), FONT, 0.7, (255, 255, 255), 2)
    return np.vstack([banner, image])


def make_mosaic(img1, label1, img2, label2):
    img1 = add_label_banner(img1, label1)
    img2 = add_label_banner(img2, label2)

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    if h1 != h2:
        target_h = max(h1, h2)
        img1 = cv2.resize(img1, (w1, target_h))
        img2 = cv2.resize(img2, (w2, target_h))

    return np.hstack([img1, img2])


def run_inference():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = [p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]

    if not images:
        print(f"Nenhuma imagem encontrada em: {input_dir}")
        return

    model1 = YOLO(MODEL_PATH)

    if DUAL_MODEL_MODE:
        model2 = YOLO(MODEL_PATH_2)
        mosaic_dir = output_dir / "mosaic"
        mosaic_dir.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        image1 = cv2.imread(str(img_path))

        results1 = model1(str(img_path), conf=CONF_THRESHOLD)
        for result in results1:
            draw_boxes(image1, result, model1.names, BOX_COLOR)

        out_path = output_dir / img_path.name
        cv2.imwrite(str(out_path), image1)
        print(f"Salvo: {out_path}")

        if DUAL_MODEL_MODE:
            image2 = cv2.imread(str(img_path))
            results2 = model2(str(img_path), conf=CONF_THRESHOLD)
            for result in results2:
                draw_boxes(image2, result, model2.names, MODEL_2_BOX_COLOR)

            mosaic = make_mosaic(
                image1,
                f"Modelo 1: {Path(MODEL_PATH).stem}",
                image2,
                f"Modelo 2: {Path(MODEL_PATH_2).stem}",
            )
            mosaic_path = mosaic_dir / img_path.name
            cv2.imwrite(str(mosaic_path), mosaic)
            print(f"Mosaico salvo: {mosaic_path}")

    print(f"\n{len(images)} imagem(ns) processada(s).")


if __name__ == "__main__":
    run_inference()
