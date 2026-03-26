"""
1. Coloque os vídeos em uma pasta e execute pelo terminal o script
2. Use no terminal com: python timelapse_videos.py --input_dir ./videos/ --output timelapse.mp4 --frame_skip 10
3. Para usar GPU: adicione --gpu (ou --no-gpu para forçar CPU)
4. Para processar múltiplas pastas: aponte --input_dir para a pasta pai contendo subpastas com .mp4
   Cada subpasta gerará um timelapse separado em --output (tratado como diretório nesse caso)
"""

import argparse
import logging
import queue
import subprocess
import threading
from pathlib import Path
from typing import List, Tuple

import cv2
from tqdm import tqdm

_SENTINEL = object()  # sinaliza fim da fila

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)


def check_gpu() -> bool:
    """
    Verifica se há suporte a CUDA disponível.
    Tenta opencv-cuda primeiro; cai para torch se opencv não tiver suporte CUDA.
    """
    try:
        count = cv2.cuda.getCudaEnabledDeviceCount()
        if count > 0:
            logging.info(f"GPU detectada via OpenCV CUDA: {count} dispositivo(s)")
            return True
    except AttributeError:
        pass

    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            logging.info(f"GPU detectada via PyTorch: {name}")
            return True
    except ImportError:
        pass

    logging.info("Nenhuma GPU CUDA disponível, usando CPU")
    return False


def get_sorted_videos(directory: Path) -> List[Path]:
    """
    Retorna lista de vídeos .mp4 ordenados pelo nome.
    """
    videos = sorted(directory.glob("*.mp4"))

    if not videos:
        raise ValueError("Nenhum vídeo .mp4 encontrado no diretório.")

    return videos


def get_input_folders(input_dir: Path) -> List[Path]:
    """
    Retorna lista de pastas a processar.
    Se input_dir contém subpastas com .mp4, retorna essas subpastas ordenadas.
    Caso contrário, retorna [input_dir] para processar diretamente.
    """
    subdirs = sorted([d for d in input_dir.iterdir() if d.is_dir() and any(d.glob("*.mp4"))])
    if subdirs:
        return subdirs
    return [input_dir]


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


def _check_nvenc() -> bool:
    """Verifica se ffmpeg com h264_nvenc está disponível."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=5,
        )
        return "h264_nvenc" in result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def open_writer(output_path: Path, fps: float, width: int, height: int,
                use_gpu: bool = False) -> Tuple[object, bool]:
    """
    Abre writer de vídeo. Retorna (writer, is_ffmpeg).
    Se use_gpu e nvenc disponível: subprocess ffmpeg + h264_nvenc.
    Caso contrário: OpenCV mp4v (CPU).
    """
    if use_gpu:
        if _check_nvenc():
            cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{width}x{height}",
                "-pix_fmt", "bgr24",
                "-r", str(fps),
                "-i", "pipe:0",
                "-c:v", "h264_nvenc",
                "-preset", "p4",
                "-pix_fmt", "yuv420p",
                str(output_path),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
            logging.info("Encoding com NVENC (ffmpeg + h264_nvenc)")
            return proc, True
        logging.warning("h264_nvenc não encontrado no ffmpeg, usando mp4v (CPU)")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, (width, height)), False


def write_frame(writer: object, is_ffmpeg: bool, frame) -> None:
    if is_ffmpeg:
        writer.stdin.write(frame.tobytes())
    else:
        writer.write(frame)


def close_writer(writer: object, is_ffmpeg: bool) -> None:
    if is_ffmpeg:
        writer.stdin.close()
        writer.wait()
    else:
        writer.release()


def _process_on_gpu(frame):
    """
    Envia frame para GPU via PyTorch, executa operações e retorna numpy.
    Ponto de extensão: adicione transformações CUDA aqui.
    """
    import torch
    tensor = torch.from_numpy(frame).to("cuda", non_blocking=True)
    # ponto de extensão: operações GPU aqui (ex: tensor = tensor.flip(-1))
    return tensor.cpu().numpy()


def _reader_worker(cap: cv2.VideoCapture, frame_skip: int, use_gpu: bool,
                   frame_queue: queue.Queue, pbar: tqdm,
                   shutdown: threading.Event) -> None:
    """
    Thread leitora (producer): lê e filtra frames, envia para a fila.
    Para quando shutdown é sinalizado ou o vídeo termina.
    """
    frame_id = 0

    try:
        while not shutdown.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % frame_skip == 0:
                if use_gpu:
                    frame = _process_on_gpu(frame)
                # put com timeout para não bloquear se shutdown for sinalizado
                while not shutdown.is_set():
                    try:
                        frame_queue.put(frame, timeout=0.5)
                        break
                    except queue.Full:
                        continue

            frame_id += 1
            pbar.update(1)
    finally:
        frame_queue.put(_SENTINEL)


def process_videos(videos: List[Path], output_path: Path, frame_skip: int, use_gpu: bool = False):
    """
    Processa os vídeos e gera o timelapse.
    Usa 2 threads por vídeo: leitora (decode + GPU) e escritora (encode).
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
    logging.info(f"Modo: {'GPU (CUDA)' if use_gpu else 'CPU'} | Threads: 2 (leitora + escritora)")

    writer, is_ffmpeg = open_writer(output_path, fps, width, height, use_gpu)
    shutdown = threading.Event()
    total_frames_written = 0

    try:
        for video in tqdm(videos, desc="Vídeos", unit="vídeo"):
            if shutdown.is_set():
                break

            logging.info(f"Processando: {video.name}")
            cap = cv2.VideoCapture(str(video))

            if not cap.isOpened():
                logging.warning(f"Não foi possível abrir o vídeo, pulando: {video.name}")
                continue

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_queue: queue.Queue = queue.Queue(maxsize=32)

            with tqdm(total=total_frames, desc=video.name, unit="frame", leave=False) as pbar:
                reader = threading.Thread(
                    target=_reader_worker,
                    args=(cap, frame_skip, use_gpu, frame_queue, pbar, shutdown),
                    daemon=True,
                )
                reader.start()

                # thread principal: escritora (consumer)
                while True:
                    try:
                        frame = frame_queue.get(timeout=0.5)
                    except queue.Empty:
                        if not reader.is_alive():
                            break
                        continue
                    if frame is _SENTINEL:
                        break
                    write_frame(writer, is_ffmpeg, frame)
                    total_frames_written += 1

                reader.join()

            cap.release()

    except KeyboardInterrupt:
        logging.warning("Interrompido pelo usuário, encerrando...")
        shutdown.set()
    finally:
        close_writer(writer, is_ffmpeg)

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

    parser.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Usar GPU CUDA (padrão: auto-detectar)",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)

    if not input_dir.exists():
        raise FileNotFoundError(f"Diretório não encontrado: {input_dir}")

    if args.gpu is None:
        use_gpu = check_gpu()
    else:
        use_gpu = args.gpu
        if use_gpu and not check_gpu():
            logging.warning("GPU solicitada mas CUDA não disponível, usando CPU")
            use_gpu = False

    folders = get_input_folders(input_dir)

    if len(folders) > 1:
        # múltiplas pastas: output_path é tratado como diretório de saída
        output_path.mkdir(parents=True, exist_ok=True)
        logging.info(f"{len(folders)} pasta(s) encontrada(s) para processar")

        for i, folder in enumerate(folders, 1):
            logging.info(f"--- [{i}/{len(folders)}] Iniciando pasta: {folder.name} ---")
            try:
                videos = get_sorted_videos(folder)
                logging.info(f"{len(videos)} vídeo(s) encontrado(s) em '{folder.name}'")
                folder_output = output_path / f"{folder.name}_timelapse.mp4"
                process_videos(videos, folder_output, args.frame_skip, use_gpu)
            except ValueError as e:
                logging.warning(f"Pulando pasta '{folder.name}': {e}")

        logging.info("Todas as pastas foram processadas.")
    else:
        videos = get_sorted_videos(folders[0])
        logging.info(f"{len(videos)} vídeo(s) encontrado(s)")
        process_videos(videos, output_path, args.frame_skip, use_gpu)


if __name__ == "__main__":
    main()
