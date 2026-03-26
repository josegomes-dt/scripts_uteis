#!/usr/bin/env python3
"""
join_timelapses.py — Junta timelapses já prontos em um mosaico sincronizado.

Layout padrão (4 colunas):
  SelfCheckout  | EntradaCheckout3 | EntradaCheckout2 | Fila
  Checkout1     | Potes            | Vidro            | EntradaOrganizadoresPlasticos
  Entradafundo  | PassantesEsquerda

Uso:
    python join_timelapses.py *.mp4 -o mosaic.mp4
    python join_timelapses.py *.mp4 -o mosaic.mp4 --cols 4 --tile-width 640 --tile-height 360

Sincronização: todos os clips são cortados para a duração do mais curto.
Labels: lidos do nome do arquivo (ex: SelfCheckout_timelapse.mp4 → "SelfCheckout").
Os arquivos são automaticamente reordenados conforme o layout padrão quando possível.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


# ── Layout padrão ──────────────────────────────────────────────────────────────

# Cada entrada: (substring_do_filename, label_exibido_no_mosaico)
# A ordem desta lista define a posição no grid (linha a linha, 4 colunas):
#   SelfCheckout  | EntradaCheckout3 | EntradaCheckout2 | Fila
#   Checkout1     | Potes            | Vidro            | EntradaOrganizadoresPlasticos
#   Entradafundo  | PassantesEsquerda
CAMERA_MAP: list[tuple[str, str]] = [
    ('Entrada_Self_Checkout',           'SelfCheckout'),
    ('Entrada_Checkout_03',             'EntradaCheckout3'),
    ('Entrada_Checkout_02',             'EntradaCheckout2'),
    ('Filas',                           'Fila'),
    ('Checkout_01',                     'Checkout1'),
    ('Potes',                           'Potes'),
    ('Vidro',                           'Vidro'),
    ('Entrada_Organizadores_Plasticos', 'EntradaOrganizadoresPlasticos'),
    ('Entrada_Fundo',                   'Entradafundo'),
    ('Passantes_Esquerda',              'PassantesEsquerda'),
]

DEFAULT_COLS = 4


# ── Utilitários ────────────────────────────────────────────────────────────────

def probe_duration(path: Path) -> float:
    cmd = [
        'ffprobe', '-v', 'quiet', '-print_format', 'json',
        '-show_streams', '-show_format', str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f'[WARN] ffprobe falhou para {path.name}', flush=True)
        return 0.0
    data = json.loads(result.stdout)
    for s in data.get('streams', []):
        if s.get('codec_type') == 'video' and 'duration' in s:
            return float(s['duration'])
    return float(data.get('format', {}).get('duration', 0))


def _match_camera(path: Path) -> tuple[int, str] | None:
    """
    Retorna (posição_no_layout, label) se o arquivo bater com alguma entrada de CAMERA_MAP.
    Compara case-insensitive contra o nome do arquivo (sem extensão).
    """
    stem = path.stem
    for idx, (keyword, label) in enumerate(CAMERA_MAP):
        if keyword.lower() in stem.lower():
            return idx, label
    return None


def label_from_path(path: Path) -> str:
    """Retorna o label do mosaico para o arquivo; usa o stem se não reconhecido."""
    match = _match_camera(path)
    if match:
        return match[1]
    return re.sub(r'_timelapse$', '', path.stem, flags=re.IGNORECASE)


def reorder_files(files: list[Path]) -> list[Path]:
    """
    Reordena os arquivos conforme CAMERA_MAP.
    Arquivos não reconhecidos são adicionados ao final na ordem original.
    """
    known   = [(f, _match_camera(f)) for f in files if _match_camera(f) is not None]
    unknown = [f for f in files if _match_camera(f) is None]
    known_sorted = sorted(known, key=lambda x: x[1][0])
    return [f for f, _ in known_sorted] + unknown


# ── Montagem ───────────────────────────────────────────────────────────────────

def build_mosaic(
    files   : list[Path],
    labels  : list[str],
    output  : Path,
    tile_w  : int,
    tile_h  : int,
    cols    : int,
    min_dur : float,
    threads : int,
    preset  : str,
) -> None:
    n = len(files)
    inputs  = []
    filters = []

    for i, (path, label) in enumerate(zip(files, labels)):
        inputs += ['-i', str(path)]
        safe_label = label.replace('\\', '\\\\').replace("'", "\\'").replace(':', '\\:')
        filters.append(
            f'[{i}:v]'
            f'trim=duration={min_dur:.3f},setpts=PTS-STARTPTS,'
            f'scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,'
            f'pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:black,'
            f"drawtext=text='{safe_label}':fontcolor=white:fontsize=24:"
            f'box=1:boxcolor=black@0.55:boxborderw=6:x=10:y=h-text_h-10'
            f'[t{i}]'
        )

    layout = '|'.join(
        f'{(i % cols) * tile_w}_{(i // cols) * tile_h}' for i in range(n)
    )
    filters.append(
        ''.join(f'[t{i}]' for i in range(n)) +
        f'xstack=inputs={n}:layout={layout}:fill=black[out]'
    )

    cmd = (
        ['ffmpeg', '-y', '-threads', str(threads)]
        + inputs
        + [
            '-filter_complex', ';'.join(filters),
            '-map', '[out]',
            '-c:v', 'libx264', '-preset', preset, '-crf', '23',
            '-threads', str(threads),
            str(output),
        ]
    )
    subprocess.run(cmd, check=True)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Junta timelapses prontos em um mosaico sincronizado.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='\n'.join([
            'Exemplos:',
            '  %(prog)s *.mp4',
            '  %(prog)s *.mp4 -o mosaico.mp4 --tile-width 640 --tile-height 360',
            '  %(prog)s *.mp4 --threads 4 --preset fast',
        ]),
    )
    parser.add_argument('files', nargs='+', help='Arquivos de timelapse de entrada')
    parser.add_argument('-o', '--output', default='mosaic_output.mp4',
                        help='Arquivo de saída (default: mosaic_output.mp4)')
    parser.add_argument('--cols', type=int, default=DEFAULT_COLS,
                        help=f'Colunas no grid (default: {DEFAULT_COLS})')
    parser.add_argument('--tile-width',  type=int, default=640,
                        help='Largura de cada tile em pixels (default: 640)')
    parser.add_argument('--tile-height', type=int, default=360,
                        help='Altura de cada tile em pixels (default: 360)')
    parser.add_argument('--threads', type=int, default=2,
                        help='Threads do ffmpeg (default: 2)')
    parser.add_argument('--preset', default='ultrafast',
                        choices=['ultrafast','superfast','veryfast','faster','fast','medium','slow'],
                        help='Preset de encode (default: ultrafast)')
    args = parser.parse_args()

    files = [Path(f) for f in args.files]

    # Reordenar conforme layout padrão
    files = reorder_files(files)

    # Validar arquivos
    missing = [f for f in files if not f.exists()]
    if missing:
        for f in missing:
            print(f'[ERRO] Arquivo não encontrado: {f}')
        sys.exit(1)

    SEP = '─' * 62
    print(SEP)
    print(f'Arquivos de entrada: {len(files)}')

    # Duração de cada arquivo
    durations = {}
    for f in files:
        dur = probe_duration(f)
        durations[f] = dur
        print(f'  {f.name:40s}  {dur:.1f}s  ({dur/60:.1f} min)')

    min_dur = min(durations.values())
    max_dur = max(durations.values())
    print()
    print(f'Duração mínima (sincronização): {min_dur:.1f}s  ({min_dur/60:.1f} min)')
    if max_dur - min_dur > 1:
        print(f'  [INFO] Clips mais longos serão cortados em {min_dur:.1f}s')

    labels = [label_from_path(f) for f in files]
    print()
    print('Labels:')
    for f, lbl in zip(files, labels):
        print(f'  {f.name:40s}  →  {lbl}')

    out = Path(args.output)
    tile_info = f'{args.tile_width}×{args.tile_height}px'
    print()
    print(f'Montando mosaico  ({len(files)} câmeras, {args.cols} cols, {tile_info})...')
    print(f'  threads={args.threads}  preset={args.preset}')

    try:
        build_mosaic(
            files, labels, out,
            args.tile_width, args.tile_height, args.cols,
            min_dur, args.threads, args.preset,
        )
    except subprocess.CalledProcessError as exc:
        print(f'[ERRO] ffmpeg falhou: {exc}')
        sys.exit(1)

    print()
    print(f'Pronto!  →  {out.resolve()}')
    print(SEP)


if __name__ == '__main__':
    main()
