import os

import boto3

# ── Configurações globais ──────────────────────────────────────────────────────
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION")

BUCKET_NAME = os.getenv("BUCKET_NAME")
CAMERAS = ["camera02", "camera03", "camera04", "camera05", "camera10"]
DATE_TO_SEARCH = "20260308"
DOWNLOAD_DIR = "./aios-americanas-interlagos-videos"
# ──────────────────────────────────────────────────────────────────────────────


def get_s3_client():
    return boto3.client(
        "s3",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
    )


def list_videos_for_camera(s3, camera: str) -> list[str]:
    """Retorna os keys dos vídeos na pasta da câmera que contêm a data buscada."""
    prefix = f"{camera}/"
    paginator = s3.get_paginator("list_objects_v2")

    keys = []
    for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            filename = key.split("/")[-1]
            if DATE_TO_SEARCH in filename and filename.endswith(".mp4"):
                keys.append(key)

    return keys


def download_video(s3, key: str, camera: str):
    filename = key.split("/")[-1]
    camera_dir = os.path.join(DOWNLOAD_DIR, camera)
    os.makedirs(camera_dir, exist_ok=True)

    dest_path = os.path.join(camera_dir, filename)
    if os.path.exists(dest_path):
        print(f"  [SKIP] Já existe: {dest_path}")
        return

    print(f"  [DOWN] {key} → {dest_path}")
    s3.download_file(BUCKET_NAME, key, dest_path)
    print(f"  [OK]   {filename}")


def main():
    s3 = get_s3_client()

    for camera in CAMERAS:
        print(f"\n[{camera}] Buscando vídeos com data {DATE_TO_SEARCH}...")
        keys = list_videos_for_camera(s3, camera)

        if not keys:
            print(f"  Nenhum vídeo encontrado.")
            continue

        print(f"  {len(keys)} vídeo(s) encontrado(s).")
        for key in keys:
            download_video(s3, key, camera)

    print("\nConcluído.")


if __name__ == "__main__":
    main()
