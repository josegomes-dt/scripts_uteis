"""
1. Coloque os vídeos em uma pasta e execute pelo terminal o script
2. Use no terminal com: python timelapse_videos.py --input_dir ./videos/ --output timelapse.mp4 --frame_skip 10
"""

import argparse
import logging
from pathlib import Path
from typing import List

import cv2
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)


def get_sorted_videos(directory: Path) -> List[Path]:
    """
    Retorna lista de vídeos .mp4 ordenados pelo nome.
    """
    videos = sorted(directory.glob("*.mp4"))

    if not videos:
        raise ValueError("Nenhum vídeo .mp4 encontrado no diretório.")

    return videos


def get_video_properties(video_path: Path):
    """
    Obtém propriedades do primeiro vídeo.
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    return fps, width, height


def create_writer(output_path: Path, fps: float, width: int, height: int):
    """
    Cria o writer de vídeo.
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    return cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))


def process_videos(videos: List[Path], output_path: Path, frame_skip: int):
    """
    Processa os vídeos e gera o timelapse.
    """

    video_props = None
    for v in videos:
        try:
            video_props = get_video_properties(v)
            break
        except RuntimeError as e:
            logging.warning(f"{e}, pulando para obter propriedades do próximo.")

    if video_props is None:
        raise RuntimeError(
            "Nenhum vídeo utilizável encontrado para obter propriedades."
        )

    fps, width, height = video_props

    logging.info(f"FPS: {fps}")
    logging.info(f"Resolução: {width}x{height}")
    logging.info(f"Frame skip: {frame_skip}")

    writer = create_writer(output_path, fps, width, height)

    total_frames_written = 0

    for video in tqdm(videos, desc="Vídeos", unit="vídeo"):
        logging.info(f"Processando: {video.name}")

        cap = cv2.VideoCapture(str(video))

        if not cap.isOpened():
            logging.warning(f"Não foi possível abrir o vídeo, pulando: {video.name}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_id = 0

        with tqdm(total=total_frames, desc=video.name, unit="frame", leave=False) as pbar:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                if frame_id % frame_skip == 0:
                    writer.write(frame)
                    total_frames_written += 1

                frame_id += 1
                pbar.update(1)

        cap.release()

    writer.release()

    logging.info(f"Timelapse gerado: {output_path}")
    logging.info(f"Total de frames escritos: {total_frames_written}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gera timelapse a partir de múltiplos vídeos ordenados."
    )

    parser.add_argument(
        "--input_dir", type=str, required=True, help="Diretório com os vídeos"
    )

    parser.add_argument(
        "--output", type=str, default="timelapse.mp4", help="Arquivo de saída"
    )

    parser.add_argument(
        "--frame_skip",
        type=int,
        default=60,
        help="Pular N frames (ex: 10 = pega 1 a cada 10)",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)

    if not input_dir.exists():
        raise FileNotFoundError(f"Diretório não encontrado: {input_dir}")

    videos = get_sorted_videos(input_dir)

    logging.info(f"{len(videos)} vídeos encontrados")

    process_videos(videos, output_path, args.frame_skip)


if __name__ == "__main__":
    main()
