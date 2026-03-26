import glob
import os
import subprocess

PROJECT_ID = "e4d7d6a5-13ab-42b7-8f33-fd980e8d5d37"
DATASET_NAME = "Person Detection - Model Small"
API_KEY = "x6Q-6kXCmA7jvtgsSefySkMUCWxd_ovfMz81Ucyo3F8"
DATASETS_DIR = (
    "/home/miessigomes/Documentos/dtLabs/AutoLabbeled_Dataset/internal_folder-reviewed"
)

datasets = sorted(glob.glob(os.path.join(DATASETS_DIR, "*.zip")))

if not datasets:
    print("Nenhum arquivo .zip encontrado.")
    exit(1)

print(f"{len(datasets)} arquivo(s) encontrado(s).\n")

for path in datasets:
    cmd = ["dojo", "upload", path, "-p", PROJECT_ID, "-n", DATASET_NAME, "-t", API_KEY]
    print(f"Uploading: {path}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Erro no upload de {path} (código {result.returncode})")
    else:
        print(f"OK: {path}\n")
