#!/usr/bin/env python3
"""
Percorre recursivamente até 2 pastas em busca de arquivos .zip.
Dentro de cada .zip, mantém apenas as imagens que possuem um .txt correspondente (labels).
Gera um novo .zip salvo em '<pasta>-reviewed/' com o sufixo '_reviewed.zip'.

Uso:
    python review_zips.py <pasta1> [pasta2]
"""

import sys
import zipfile
import tempfile
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.tif', '.webp'}

print_lock = threading.Lock()


def log(msg: str) -> None:
    with print_lock:
        print(msg)


def process_zip(zip_path: Path, output_dir: Path) -> int:
    """Processa um zip, salva o resultado em output_dir e retorna o nº de pares."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (zip_path.stem + '_reviewed.zip')

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(tmpdir)

        pairs = []
        for f in tmpdir.rglob('*'):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                txt_file = f.with_suffix('.txt')
                if txt_file.exists():
                    pairs.append((f, txt_file))

        if not pairs:
            log(f"  [SKIP] Nenhum par imagem+txt encontrado em '{zip_path.name}'")
            return 0

        with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zf_out:
            for img_file, txt_file in pairs:
                zf_out.write(img_file, img_file.relative_to(tmpdir))
                zf_out.write(txt_file, txt_file.relative_to(tmpdir))

        log(f"  [OK] '{zip_path.name}' -> '{output_path}' ({len(pairs)} par(es))")
        return len(pairs)


def collect_zips(root_dir: Path) -> list[Path]:
    return sorted(
        p for p in root_dir.rglob('*.zip')
        if not p.stem.endswith('_reviewed')
    )


def process_folder(root_dir: Path, output_dir: Path, executor: ThreadPoolExecutor) -> dict:
    """Submete todos os zips de root_dir ao executor e retorna os futures."""
    zip_files = collect_zips(root_dir)
    if not zip_files:
        log(f"[AVISO] Nenhum .zip encontrado em '{root_dir}'.")
        return {}

    log(f"[{root_dir.name}] {len(zip_files)} arquivo(s) .zip encontrado(s) -> '{output_dir}'")
    return {executor.submit(process_zip, zf, output_dir): zf for zf in zip_files}


def main() -> None:
    if len(sys.argv) < 2:
        print("Uso: python review_zips.py <pasta1> [pasta2]")
        sys.exit(1)

    input_paths = [Path(p) for p in sys.argv[1:3]]  # aceita no máximo 2

    for p in input_paths:
        if not p.exists():
            print(f"Erro: pasta '{p}' não encontrada.")
            sys.exit(1)

    # Pasta de saída fica no mesmo nível da pasta de entrada, com sufixo '-reviewed'
    output_dirs = [p.parent / (p.name + '-reviewed') for p in input_paths]

    print()
    total_pairs = 0
    max_workers = min(8, sum(len(collect_zips(p)) for p in input_paths) or 1)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        all_futures = {}
        for root_dir, output_dir in zip(input_paths, output_dirs):
            all_futures.update(process_folder(root_dir, output_dir, executor))

        print()
        for future in as_completed(all_futures):
            zip_path = all_futures[future]
            try:
                total_pairs += future.result()
            except Exception as e:
                log(f"  [ERRO] '{zip_path.name}': {e}")

    print(f"\nTotal de pares imagem+label: {total_pairs}")
    print("Concluído.")


if __name__ == '__main__':
    main()
