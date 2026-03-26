#!/usr/bin/env python3
"""
Mosaic Video Creator

Joins videos from multiple camera folders into a single synchronized mosaic.
All cameras are trimmed to their common overlapping time window so they stay in sync.
Each tile shows the camera label in the top-left corner.

Video filename format expected: camera02_20260308_120450.mp4

Usage:
    python mosaic_video_2.py /path/to/cameras
    python mosaic_video_2.py /path/to/cameras -o saida.mp4 --speed 4
    python mosaic_video_2.py /path/to/cameras --cols 2 --tile-width 960 --tile-height 540
"""

import os
import re
import json
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import sys

from tqdm import tqdm

# ── Default camera configuration ──────────────────────────────────────────────

CAMERAS = ['camera02', 'camera03', 'camera04', 'camera05', 'camera10']
LABELS  = {
    'camera02': 'Camera 02 (Caixas)',
    'camera03': 'Camera 03 (Caixas)',
    'camera04': 'Camera 04 (Caixas)',
    'camera05': 'Camera 05 (Caixas)',
    'camera10': 'Camera 10 (Filas)',
}

PATTERN = re.compile(r'(camera\d+)_(\d{8})_(\d{6})\.mp4$', re.IGNORECASE)


# ── Utilities ──────────────────────────────────────────────────────────────────

def log(msg: str = '', end: str = '\n') -> None:
    print(msg, end=end, flush=True)


def parse_ts(filename: str) -> datetime | None:
    """Parse start timestamp from a video filename."""
    m = PATTERN.match(os.path.basename(filename))
    if not m:
        return None
    return datetime.strptime(f'{m.group(2)}_{m.group(3)}', '%Y%m%d_%H%M%S')


def probe_duration(path: Path) -> float:
    """Return video duration in seconds via ffprobe. Returns 0.0 on failure."""
    cmd = [
        'ffprobe', '-v', 'quiet', '-print_format', 'json',
        '-show_streams', '-show_format', str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log(f'  [WARN] ffprobe failed for {path.name}: {result.stderr.strip()!r}')
        return 0.0
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        log(f'  [WARN] ffprobe returned invalid JSON for {path.name}')
        return 0.0
    # Prefer stream-level duration for accuracy
    for s in data.get('streams', []):
        if s.get('codec_type') == 'video' and 'duration' in s:
            return float(s['duration'])
    return float(data.get('format', {}).get('duration', 0))


def scan_camera(cam_dir: Path, pbar: 'tqdm | None' = None) -> list[tuple[datetime, datetime, Path]]:
    """Return sorted list of (start, end, path) for all valid .mp4 files."""
    entries = []
    files = sorted(cam_dir.glob('*.[Mm][Pp]4'))
    for f in files:
        if pbar:
            pbar.set_postfix_str(f.name, refresh=True)
        ts = parse_ts(f.name)
        if ts is None:
            continue
        dur = probe_duration(f)
        if dur > 0:
            entries.append((ts, ts + timedelta(seconds=dur), f))
        if pbar:
            pbar.update(1)
    return entries


def common_window(
    all_videos: dict[str, list[tuple[datetime, datetime, Path]]]
) -> tuple[datetime, datetime]:
    """Find the overlapping time window common to all cameras."""
    starts = [v[0][0]  for v in all_videos.values() if v]
    ends   = [v[-1][1] for v in all_videos.values() if v]
    return max(starts), min(ends)


# ── FFmpeg steps ───────────────────────────────────────────────────────────────

def build_camera_clip(
    videos      : list[tuple[datetime, datetime, Path]],
    t_start     : datetime,
    t_end       : datetime,
    output      : Path,
    speed       : float = 1.0,
    frame_skip  : int   = 60,
    threads     : int   = 2,
    preset      : str   = 'ultrafast',
) -> None:
    """
    Trim and concatenate all segments of one camera to cover [t_start, t_end].
    frame_skip: keep 1 out of every N frames (1 = keep all, 60 = keep every 60th).
    speed: additional PTS-based speed-up applied after frame skip.
    Output is video-only (no audio track).
    """
    relevant = [(s, e, p) for s, e, p in videos if e > t_start and s < t_end]
    if not relevant:
        raise ValueError('No video segments overlap the common window')

    inputs  = []
    trims   = []

    for i, (v_s, v_e, path) in enumerate(relevant):
        ss = max(0.0, (t_start - v_s).total_seconds())
        et = min((v_e - v_s).total_seconds(), (t_end - v_s).total_seconds())
        inputs += ['-i', str(path)]
        trims.append(
            f'[{i}:v]trim=start={ss:.3f}:end={et:.3f},setpts=PTS-STARTPTS[s{i}]'
        )

    n = len(relevant)
    seg_labels = ''.join(f'[s{i}]' for i in range(n))
    filters = trims + [f'{seg_labels}concat=n={n}:v=1:a=0[cat]']

    current = '[cat]'

    if frame_skip > 1:
        # Select every Nth frame and reset PTS so output plays at source framerate
        filters.append(
            f"{current}select='not(mod(n\\,{frame_skip}))',"
            f'setpts=N/FRAME_RATE/TB[skipped]'
        )
        current = '[skipped]'

    if speed != 1.0:
        filters.append(f'{current}setpts={1.0 / speed:.6f}*PTS[sped]')
        current = '[sped]'

    out_label = current

    cmd = ['ffmpeg', '-y', '-threads', str(threads)] + inputs + [
        '-filter_complex', ';'.join(filters),
        '-map', out_label,
        '-c:v', 'libx264', '-preset', preset, '-crf', '23', '-an',
        '-threads', str(threads),
        str(output),
    ]
    subprocess.run(cmd, check=True, stderr=subprocess.PIPE)


def build_mosaic(
    segments : list[tuple[str, str, Path]],
    output   : Path,
    tile_w   : int,
    tile_h   : int,
    cols     : int,
    threads  : int = 2,
    preset   : str = 'ultrafast',
) -> None:
    """
    Combine per-camera clips into a labelled mosaic grid.
    segments: list of (camera_name, display_label, clip_path)
    """
    n       = len(segments)
    inputs  = []
    filters = []

    for i, (_, label, path) in enumerate(segments):
        inputs += ['-i', str(path)]
        # Escape single quotes for FFmpeg drawtext
        safe_label = label.replace('\\', '\\\\').replace("'", "\\'").replace(':', '\\:')
        filters.append(
            f'[{i}:v]'
            f'scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,'
            f'pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:black,'
            f"drawtext=text='{safe_label}':fontcolor=white:fontsize=24:"
            f'box=1:boxcolor=black@0.55:boxborderw=6:x=10:y=10'
            f'[t{i}]'
        )

    layout = '|'.join(
        f'{(i % cols) * tile_w}_{(i // cols) * tile_h}' for i in range(n)
    )
    filters.append(
        f'{"".join(f"[t{i}]" for i in range(n))}'
        f'xstack=inputs={n}:layout={layout}:fill=black[out]'
    )

    cmd = ['ffmpeg', '-y', '-threads', str(threads)] + inputs + [
        '-filter_complex', ';'.join(filters),
        '-map', '[out]',
        '-c:v', 'libx264', '-preset', preset, '-crf', '23',
        '-threads', str(threads),
        str(output),
    ]
    subprocess.run(cmd, check=True)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Build a synchronized mosaic video from multiple camera folders.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='\n'.join([
            'Examples:',
            '  %(prog)s /data/cameras',
            '  %(prog)s /data/cameras -o timelapse_mosaic.mp4 --frame-skip 60',
            '  %(prog)s /data/cameras -o timelapse_mosaic.mp4 --frame-skip 30 --speed 2',
            '  %(prog)s /data/cameras --cols 2 --tile-width 960 --tile-height 540',
            '  %(prog)s /data/cameras --cameras camera02 camera03 camera10',
        ]),
    )
    parser.add_argument('base_dir',
                        help='Base directory containing camera sub-folders')
    parser.add_argument('-o', '--output', default='mosaic_output.mp4',
                        help='Output file path (default: mosaic_output.mp4)')
    parser.add_argument('--cameras', nargs='+', default=CAMERAS,
                        help=f'Camera folder names to include (default: {CAMERAS})')
    parser.add_argument('--cols', type=int, default=3,
                        help='Number of columns in the mosaic grid (default: 3)')
    parser.add_argument('--tile-width',  type=int, default=640,
                        help='Width of each camera tile in pixels (default: 640)')
    parser.add_argument('--tile-height', type=int, default=360,
                        help='Height of each camera tile in pixels (default: 360)')
    parser.add_argument('--speed', type=float, default=1.0,
                        help='Playback speed factor: 1=real-time, 4=4x timelapse (default: 1.0)')
    parser.add_argument('--frame-skip', type=int, default=60,
                        help='Keep 1 out of every N frames (1=keep all, 60=keep every 60th frame) (default: 60)')
    parser.add_argument('--threads', type=int, default=2,
                        help='Number of CPU threads for ffmpeg (default: 2). Lower = less CPU/RAM usage.')
    parser.add_argument('--preset', default='ultrafast',
                        choices=['ultrafast','superfast','veryfast','faster','fast','medium','slow'],
                        help='ffmpeg encoding preset (default: ultrafast). Faster = less CPU, larger file.')
    args = parser.parse_args()

    base = Path(args.base_dir)
    SEP  = '─' * 62

    wall_start = time.monotonic()

    # ── 1. Scan camera folders ───────────────────────────────────────────────
    log(SEP)
    log('Scanning camera folders...')
    all_videos: dict[str, list] = {}

    # Count total files across all cameras for the progress bar
    total_files = sum(
        len(list((base / cam).glob('*.[Mm][Pp]4')))
        for cam in args.cameras
        if (base / cam).is_dir()
    )

    with tqdm(total=total_files, desc='Scanning', unit='file', ncols=80) as pbar:
        for cam in args.cameras:
            cam_dir = base / cam
            if not cam_dir.is_dir():
                log(f'  [!] {cam}: folder not found – skipping')
                continue
            pbar.set_description(f'Scanning {cam}')
            videos = scan_camera(cam_dir, pbar)
            if not videos:
                log(f'  [!] {cam}: no valid .mp4 files found – skipping')
                continue
            all_videos[cam] = videos
            t0, t1 = videos[0][0], videos[-1][1]
            tqdm.write(f'  [+] {cam}: {len(videos)} video(s)  '
                       f'[{t0.strftime("%Y-%m-%d %H:%M:%S")} → {t1.strftime("%H:%M:%S")}]')

    if len(all_videos) < 2:
        log('Error: at least 2 cameras are needed to build a mosaic.')
        sys.exit(1)

    # ── 2. Compute common time window ────────────────────────────────────────
    log()
    t_start, t_end = common_window(all_videos)
    duration       = (t_end - t_start).total_seconds()
    log(f'Common window : {t_start}  →  {t_end}')
    log(f'Duration      : {duration:.1f}s  ({duration / 60:.1f} min)')

    if t_start >= t_end:
        log('Error: no common overlapping time window found across cameras.')
        sys.exit(1)

    # ── 3. Build per-camera clips ────────────────────────────────────────────
    log()
    log('Building per-camera clips...')

    with tempfile.TemporaryDirectory(prefix='mosaic_tmp_') as tmpdir:
        tmp      = Path(tmpdir)
        segments : list[tuple[str, str, Path]] = []

        with tqdm(total=len(all_videos), desc='Clips', unit='cam', ncols=80) as pbar:
            for cam, videos in all_videos.items():
                pbar.set_description(f'Clip {cam}')
                label     = LABELS.get(cam, cam.replace('camera', 'Camera '))
                clip_path = tmp / f'{cam}.mp4'
                try:
                    build_camera_clip(videos, t_start, t_end, clip_path, args.speed, args.frame_skip, args.threads, args.preset)
                    segments.append((cam, label, clip_path))
                    tqdm.write(f'  [+] {cam}  ({len(videos)} segment(s)) OK')
                except subprocess.CalledProcessError as exc:
                    stderr = exc.stderr.decode(errors='replace') if exc.stderr else ''
                    tqdm.write(f'  [!] {cam} FAILED\n    {stderr[-400:]}')
                except Exception as exc:
                    tqdm.write(f'  [!] {cam} FAILED\n    {exc}')
                pbar.update(1)

        if len(segments) < 2:
            log('Error: not enough clips to assemble the mosaic.')
            sys.exit(1)

        # ── 4. Assemble mosaic ───────────────────────────────────────────────
        log()
        tile_info = f'{args.tile_width}×{args.tile_height}px'
        log(f'Assembling mosaic  ({len(segments)} cameras, {args.cols} cols, {tile_info})...')
        out = Path(args.output)
        with tqdm(total=1, desc='Mosaic', unit='step', ncols=80) as pbar:
            build_mosaic(segments, out, args.tile_width, args.tile_height, args.cols, args.threads, args.preset)
            pbar.update(1)

        elapsed = time.monotonic() - wall_start
        log()
        log(f'Done!  →  {out.resolve()}')
        log(f'Total time: {elapsed:.1f}s  ({elapsed / 60:.1f} min)')
        log(SEP)


if __name__ == '__main__':
    main()
