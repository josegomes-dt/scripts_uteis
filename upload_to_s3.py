import os
from typing import Dict, Optional

import boto3
from botocore.exceptions import ClientError

# ── Configurações globais ──────────────────────────────────────────────────────
VIDEOS_FOLDER = "/caminho/para/sua/pasta/de/videos"

AWS_ACCESS_KEY_ID = "SUA_ACCESS_KEY_ID"
AWS_SECRET_ACCESS_KEY = "SUA_SECRET_ACCESS_KEY"
AWS_REGION = "us-east-1"

S3_BUCKET_NAME = "nome-do-seu-bucket"
# ──────────────────────────────────────────────────────────────────────────────

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".webm", ".m4v"}


def get_s3_client():
    return boto3.client(
        "s3",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
    )


def parse_camera_folder(filename: str) -> Optional[str]:
    """Extrai o nome da câmera do início do arquivo. Ex: camera05_... → camera05"""
    name = os.path.splitext(filename)[0]
    parts = name.split("_")
    if parts and parts[0].startswith("camera"):
        return parts[0]
    return None


def upload_videos(folder: str, bucket: str):
    s3 = get_s3_client()

    video_files = [
        f
        for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f))
        and os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS
    ]

    if not video_files:
        print("Nenhum vídeo encontrado na pasta.")
        return

    print(f"{len(video_files)} vídeo(s) encontrado(s). Iniciando upload...\n")

    for i, filename in enumerate(video_files, start=1):
        local_path = os.path.join(folder, filename)

        camera_folder = parse_camera_folder(filename)
        if not camera_folder:
            print(
                f"[{i}/{len(video_files)}] ✘ Ignorado (não foi possível identificar a câmera): {filename}"
            )
            continue

        s3_key = f"{camera_folder}/{filename}"

        try:
            file_size = os.path.getsize(local_path)
            print(
                f"[{i}/{len(video_files)}] Enviando: {filename} ({file_size / 1024 / 1024:.1f} MB)"
            )
            s3.upload_file(local_path, bucket, s3_key)
            print(f"  ✔ s3://{bucket}/{s3_key}")
        except ClientError as e:
            print(f"  ✘ Erro ao enviar {filename}: {e}")
        except FileNotFoundError:
            print(f"  ✘ Arquivo não encontrado: {local_path}")

    print("\nUpload concluído.")


def upload_videos_test(folder: str, bucket: str):
    """Envia apenas 2 vídeos de câmeras diferentes para teste."""
    s3 = get_s3_client()

    video_files = [
        f
        for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f))
        and os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS
    ]

    # Seleciona 1 vídeo por câmera, para até 2 câmeras diferentes
    seen_cameras: Dict[str, str] = {}
    for filename in video_files:
        camera = parse_camera_folder(filename)
        if camera and camera not in seen_cameras:
            seen_cameras[camera] = filename
        if len(seen_cameras) == 2:
            break

    if not seen_cameras:
        print("Nenhum vídeo válido encontrado para teste.")
        return

    test_files = list(seen_cameras.values())
    print(f"[TESTE] Enviando {len(test_files)} vídeo(s) de câmeras diferentes...\n")

    for i, filename in enumerate(test_files, start=1):
        local_path = os.path.join(folder, filename)
        camera_folder = parse_camera_folder(filename)
        s3_key = f"{camera_folder}/{filename}"

        try:
            file_size = os.path.getsize(local_path)
            print(
                f"[{i}/{len(test_files)}] Enviando: {filename} ({file_size / 1024 / 1024:.1f} MB)"
            )
            s3.upload_file(local_path, bucket, s3_key)
            print(f"  ✔ s3://{bucket}/{s3_key}")
        except ClientError as e:
            print(f"  ✘ Erro ao enviar {filename}: {e}")
        except FileNotFoundError:
            print(f"  ✘ Arquivo não encontrado: {local_path}")

    print("\nTeste concluído.")


if __name__ == "__main__":
    upload_videos(VIDEOS_FOLDER, S3_BUCKET_NAME)
    # upload_videos_test(VIDEOS_FOLDER, S3_BUCKET_NAME)
