import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import boto3
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# ── Configurações globais ──────────────────────────────────────────────────────
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION")

BUCKET_NAME = os.getenv("BUCKET_NAME")
DATETIME_START = datetime(2026, 3, 20, 11, 0, 0)
DATETIME_END = datetime(2026, 3, 20, 22, 0, 0)
DOWNLOAD_DIR = "./selbetti-maravilhas-do-lar-data"
MAX_THREADS = 2
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler("download_s3_videos.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# Captura o datetime embutido no nome do arquivo, ex: ..._20260316_221100.mp4
_DT_PATTERN = re.compile(r"_(\d{8})_(\d{6})\.mp4$", re.IGNORECASE)


def get_s3_client():
    return boto3.client(
        "s3",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
    )


def parse_file_datetime(filename: str) -> datetime | None:
    """Extrai o datetime do nome do arquivo. Retorna None se não encontrar."""
    match = _DT_PATTERN.search(filename)
    if not match:
        return None
    date_str, time_str = match.group(1), match.group(2)
    return datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S")


def parse_camera_name(filename: str) -> str:
    """Extrai o nome da câmera removendo o sufixo _YYYYMMDD_HHMMSS.mp4."""
    return _DT_PATTERN.sub("", filename)


def format_size(size_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


def format_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def list_videos(s3) -> list[dict]:
    """Lista todos os .mp4 do bucket com datetime <= DATETIME_CUTOFF.
    Retorna lista de dicts com 'key' e 'size'."""
    paginator = s3.get_paginator("list_objects_v2")

    videos = []
    total_scanned = 0
    log.info("Listando objetos no bucket '%s'...", BUCKET_NAME)

    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix="cameras/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            filename = key.split("/")[-1]

            if not filename.lower().endswith(".mp4"):
                continue

            total_scanned += 1
            file_dt = parse_file_datetime(filename)

            if file_dt is None:
                log.warning("Datetime não encontrado no nome: %s — ignorado", filename)
                continue

            if DATETIME_START <= file_dt <= DATETIME_END:
                videos.append({"key": key, "size": obj["Size"]})

    log.info(
        "%d .mp4(s) escaneados — %d dentro do período.", total_scanned, len(videos)
    )
    return videos


def resolve_dest_path(filename: str) -> str:
    file_dt = parse_file_datetime(filename)
    date_folder = file_dt.strftime("%Y-%m-%d")
    camera_folder = parse_camera_name(filename)
    match = _DT_PATTERN.search(filename)
    short_name = match.group(1) + "_" + match.group(2) + ".mp4"
    return os.path.join(DOWNLOAD_DIR, date_folder, camera_folder, short_name)


def download_video(video: dict) -> tuple[str, int]:
    """Baixa um vídeo do S3. Retorna (status, bytes_baixados)."""
    key, size = video["key"], video["size"]
    s3 = get_s3_client()
    filename = key.split("/")[-1]
    dest_path = resolve_dest_path(filename)

    if os.path.exists(dest_path):
        log.debug("SKIP %s — já existe", dest_path)
        return "skip", 0

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    try:
        s3.download_file(BUCKET_NAME, key, dest_path)
        log.info("OK   %s", dest_path)
        return "ok", size
    except Exception as e:
        log.error("ERRO ao baixar %s: %s", key, e)
        return "error", 0


def measure_speed(s3, key: str, sample_bytes: int = 10 * 1024 * 1024) -> float:
    """Baixa os primeiros `sample_bytes` de um arquivo e retorna a velocidade em bytes/s."""
    print("  Medindo velocidade da conexão...", end=" ", flush=True)
    try:
        start = time.time()
        resp = s3.get_object(
            Bucket=BUCKET_NAME, Key=key, Range=f"bytes=0-{sample_bytes - 1}"
        )
        resp["Body"].read()
        elapsed = time.time() - start
        speed = sample_bytes / elapsed if elapsed > 0 else 0
        print(f"{format_size(int(speed))}/s")
        log.info("Velocidade medida: %s/s", format_size(int(speed)))
        return speed
    except Exception as e:
        log.warning("Não foi possível medir a velocidade: %s", e)
        fallback = 10 * 1024 * 1024
        print(f"falhou, usando 10 MB/s como estimativa")
        return fallback


def print_video_list(videos: list[dict]):
    print("\n" + "=" * 70)
    print(f"{'#':<5} {'Data':<12} {'Câmera':<35} {'Tamanho':>10}")
    print("-" * 70)
    for i, v in enumerate(videos, 1):
        filename = v["key"].split("/")[-1]
        file_dt = parse_file_datetime(filename)
        date_str = file_dt.strftime("%Y-%m-%d")
        camera = parse_camera_name(filename)
        already = " [JÁ EXISTE]" if os.path.exists(resolve_dest_path(filename)) else ""
        print(
            f"{i:<5} {date_str:<12} {camera:<35} {format_size(v['size']):>10}{already}"
        )
    print("=" * 70)


def main():
    s3 = get_s3_client()

    log.info(
        "Buscando vídeos de %s até %s no bucket '%s'...",
        DATETIME_START.strftime("%d/%m/%Y %H:%M"),
        DATETIME_END.strftime("%d/%m/%Y %H:%M"),
        BUCKET_NAME,
    )

    videos = list_videos(s3)

    if not videos:
        log.info("Nenhum vídeo encontrado no período.")
        return

    to_download = [
        v
        for v in videos
        if not os.path.exists(resolve_dest_path(v["key"].split("/")[-1]))
    ]
    total_size = sum(v["size"] for v in to_download)
    already_existing = len(videos) - len(to_download)

    print_video_list(videos)

    if to_download:
        speed_bps = measure_speed(s3, to_download[0]["key"])
    else:
        speed_bps = 0
    estimated_seconds = (total_size / speed_bps) if speed_bps > 0 else 0

    print(f"\n  Total encontrado : {len(videos)} vídeo(s)")
    print(f"  Já existem       : {already_existing} vídeo(s)")
    print(f"  A baixar         : {len(to_download)} vídeo(s)")
    print(f"  Tamanho total    : {format_size(total_size)}")
    print(
        f"  Tempo estimado   : {format_seconds(estimated_seconds)} (baseado na velocidade medida)"
    )
    print(f"  Threads          : {MAX_THREADS}\n")

    if not to_download:
        log.info("Todos os vídeos já estão baixados.")
        return

    confirm = input("Confirma o download? [s/N]: ").strip().lower()
    if confirm != "s":
        print("Download cancelado.")
        return

    print()
    counts = {"ok": 0, "skip": 0, "error": 0}
    bytes_downloaded = 0
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
        futures = {executor.submit(download_video, v): v for v in to_download}
        with tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="Baixando",
        ) as pbar:
            for future in as_completed(futures):
                status, size = future.result()
                counts[status] += 1
                bytes_downloaded += size
                pbar.update(size)
                pbar.set_postfix(ok=counts["ok"], erro=counts["error"])

    elapsed = time.time() - start_time
    avg_speed = bytes_downloaded / elapsed if elapsed > 0 else 0

    log.info(
        "Concluído em %s — %d baixados, %d ignorados, %d erros. Velocidade média: %s/s.",
        format_seconds(elapsed),
        counts["ok"],
        counts["skip"],
        counts["error"],
        format_size(int(avg_speed)),
    )


if __name__ == "__main__":
    main()
