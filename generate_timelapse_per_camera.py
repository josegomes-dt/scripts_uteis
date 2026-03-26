#!/usr/bin/env python3
"""
Timelapse Per Camera

Generates a synchronized timelapse video for each camera subfolder.
All cameras are trimmed to their common overlapping time window so
the resulting videos stay in sync.

Supports GPU encoding (NVIDIA NVENC) and parallel processing.

Video filename format expected: YYYYMMDD_HHMMSS.mp4

Usage:
    python generate_timelapse_per_camera.py /path/to/cameras
    python generate_timelapse_per_camera.py /path/to/cameras -o ./output --frame-skip 30 --speed 2
    python generate_timelapse_per_camera.py /path/to/cameras --gpu --workers 4
"""

import os
import re
import json
import subprocess
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import sys

from tqdm import tqdm


PATTERN = re.compile(r'(\d{8})_(\d{6})\.mp4$', re.IGNORECASE)

_print_lock = threading.Lock()


# ── Utilities ──────────────────────────────────────────────────────────────────

def log(msg: str = '', end: str = '\n') -> None:
    with _print_lock:
        print(msg, end=end, flush=True)


def parse_ts(filename: str) -> datetime | None:
    """Parse start timestamp from a video filename (YYYYMMDD_HHMMSS.mp4)."""
    m = PATTERN.search(os.path.basename(filename))
    if not m:
        return None
    return datetime.strptime(f'{m.group(1)}_{m.group(2)}', '%Y%m%d_%H%M%S')


def probe_duration(path: Path) -> float:
    """Return video duration in seconds via ffprobe. Returns 0.0 on failure."""
    cmd = [
        'ffprobe', '-v', 'quiet', '-print_format', 'json',
        '-show_streams', '-show_format', str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return 0.0
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return 0.0
    for s in data.get('streams', []):
        if s.get('codec_type') == 'video' and 'duration' in s:
            return float(s['duration'])
    return float(data.get('format', {}).get('duration', 0))


def scan_camera(cam_dir: Path) -> list[tuple[datetime, datetime, Path]]:
    """Return sorted list of (start, end, path) for all valid .mp4 files."""
    entries = []
    for f in sorted(cam_dir.glob('*.[Mm][Pp]4')):
        ts = parse_ts(f.name)
        if ts is None:
            continue
        dur = probe_duration(f)
        if dur > 0:
            entries.append((ts, ts + timedelta(seconds=dur), f))
    return entries


def detect_cameras(base: Path) -> list[str]:
    """Auto-detect all subfolders as camera folders."""
    return sorted(d.name for d in base.iterdir() if d.is_dir())


def common_window(
    all_videos: dict[str, list[tuple[datetime, datetime, Path]]]
) -> tuple[datetime, datetime]:
    """Find the overlapping time window common to all cameras."""
    starts = [v[0][0]  for v in all_videos.values() if v]
    ends   = [v[-1][1] for v in all_videos.values() if v]
    return max(starts), min(ends)


def check_nvenc() -> bool:
    """Return True if h264_nvenc is available in ffmpeg."""
    result = subprocess.run(
        ['ffmpeg', '-hide_banner', '-encoders'],
        capture_output=True, text=True
    )
    return 'h264_nvenc' in result.stdout


# ── FFmpeg ─────────────────────────────────────────────────────────────────────

def build_camera_timelapse(
    videos      : list[tuple[datetime, datetime, Path]],
    t_start     : datetime,
    t_end       : datetime,
    output      : Path,
    speed       : float = 1.0,
    frame_skip  : int   = 60,
    label       : str   = '',
    threads     : int   = 2,
    preset      : str   = 'ultrafast',
    gpu         : bool  = False,
    progress_cb : 'callable[[int], None] | None' = None,
) -> None:
    """
    Trim, concatenate, and optionally label all segments of one camera
    to cover [t_start, t_end].

    frame_skip  : keep 1 out of every N frames (1=keep all, 60=every 60th).
    speed       : additional PTS-based speed-up after frame skip.
    label       : if non-empty, draws a text overlay in the top-left corner.
    gpu         : use NVIDIA NVENC encoder (h264_nvenc) instead of libx264.
    progress_cb : called with current output frame count as ffmpeg progresses.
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
        filters.append(
            f"{current}select='not(mod(n\\,{frame_skip}))',"
            f'setpts=N/FRAME_RATE/TB[skipped]'
        )
        current = '[skipped]'

    if speed != 1.0:
        filters.append(f'{current}setpts={1.0 / speed:.6f}*PTS[sped]')
        current = '[sped]'

    if label:
        safe_label = label.replace('\\', '\\\\').replace("'", "\\'").replace(':', '\\:')
        filters.append(
            f'{current}'
            f"drawtext=text='{safe_label}':fontcolor=white:fontsize=28:"
            f'box=1:boxcolor=black@0.55:boxborderw=6:x=10:y=10'
            f'[labeled]'
        )
        current = '[labeled]'

    if gpu:
        # NVENC: p1=fastest/lowest quality … p7=slowest/best quality
        # -cq 23 is roughly equivalent to CRF 23
        encoder_flags = ['-c:v', 'h264_nvenc', '-preset', 'p1', '-cq', '23']
    else:
        encoder_flags = ['-c:v', 'libx264', '-preset', preset, '-crf', '23',
                         '-threads', str(threads)]

    cmd = (['ffmpeg', '-y', '-nostats'] +
           (['-threads', str(threads)] if not gpu else []) +
           inputs + [
               '-filter_complex', ';'.join(filters),
               '-map', current,
           ] + encoder_flags + ['-an', '-progress', 'pipe:1', str(output)])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    last_frame = 0
    for line in proc.stdout:
        if line.startswith('frame='):
            try:
                frame = int(line.split('=')[1].strip())
                if progress_cb and frame != last_frame:
                    progress_cb(frame - last_frame)
                    last_frame = frame
            except ValueError:
                pass

    proc.wait()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


# ── Worker ─────────────────────────────────────────────────────────────────────

def process_camera(
    cam        : str,
    videos     : list,
    t_start    : datetime,
    t_end      : datetime,
    out_dir    : Path,
    speed      : float,
    frame_skip : int,
    no_label   : bool,
    threads    : int,
    preset     : str,
    gpu        : bool,
    pbar       : tqdm,
    total_frames: int,
) -> tuple[str, bool, str]:
    """Process one camera and return (cam, success, message)."""
    label    = '' if no_label else cam
    out_path = out_dir / f'{cam}_timelapse.mp4'

    cam_bar = tqdm(
        total=total_frames,
        desc=f'  {cam[:35]}',
        unit='fr',
        ncols=80,
        leave=False,
        position=None,
    )

    try:
        build_camera_timelapse(
            videos, t_start, t_end, out_path,
            speed=speed, frame_skip=frame_skip, label=label,
            threads=threads, preset=preset, gpu=gpu,
            progress_cb=cam_bar.update,
        )
        cam_bar.close()
        pbar.update(1)
        return cam, True, str(out_path)
    except subprocess.CalledProcessError as exc:
        cam_bar.close()
        pbar.update(1)
        return cam, False, '(ffmpeg error — run without --gpu to see details)'
    except Exception as exc:
        cam_bar.close()
        pbar.update(1)
        return cam, False, str(exc)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Build a synchronized timelapse for each camera folder.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='\n'.join([
            'Examples:',
            '  %(prog)s /data/cameras',
            '  %(prog)s /data/cameras -o ./timelapses --frame-skip 30 --speed 2',
            '  %(prog)s /data/cameras --gpu --workers 4',
            '  %(prog)s /data/cameras --no-label',
        ]),
    )
    parser.add_argument('base_dir',
                        help='Base directory containing camera sub-folders')
    parser.add_argument('-o', '--output-dir', default='.',
                        help='Directory where timelapse files are saved (default: current dir)')
    parser.add_argument('--cameras', nargs='+', default=None,
                        help='Camera folder names to include (default: auto-detect all sub-folders)')
    parser.add_argument('--speed', type=float, default=1.0,
                        help='Playback speed factor: 1=real-time, 4=4x faster (default: 1.0)')
    parser.add_argument('--frame-skip', type=int, default=60,
                        help='Keep 1 out of every N frames (default: 60)')
    parser.add_argument('--no-label', action='store_true',
                        help='Do not draw camera name overlay on the video')
    parser.add_argument('--gpu', action='store_true',
                        help='Use NVIDIA NVENC GPU encoder (h264_nvenc) — much faster encoding')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of cameras to process in parallel (default: 1). '
                             'With --gpu, 2-4 workers is usually optimal.')
    parser.add_argument('--threads', type=int, default=2,
                        help='CPU threads per ffmpeg process (default: 2, ignored with --gpu)')
    parser.add_argument('--preset', default='ultrafast',
                        choices=['ultrafast','superfast','veryfast','faster','fast','medium','slow'],
                        help='CPU encoding preset (default: ultrafast, ignored with --gpu)')
    args = parser.parse_args()

    base    = Path(args.base_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    SEP = '─' * 62

    wall_start = time.monotonic()

    # ── 1. Resolve camera list ───────────────────────────────────────────────
    cameras = args.cameras or detect_cameras(base)
    if not cameras:
        log('Error: no camera folders found.')
        sys.exit(1)
    log(SEP)
    log(f'Cameras found : {len(cameras)}  ({", ".join(cameras)})')

    # ── 2. Check GPU ─────────────────────────────────────────────────────────
    use_gpu = args.gpu
    if use_gpu:
        if check_nvenc():
            log('GPU           : NVIDIA NVENC (h264_nvenc) ✓')
        else:
            log('[WARN] h264_nvenc not available — falling back to CPU encoding.')
            use_gpu = False

    if args.workers > 1:
        log(f'Workers       : {args.workers} cameras in parallel')

    # ── 3. Scan camera folders ───────────────────────────────────────────────
    log()
    log('Scanning camera folders...')
    all_videos: dict[str, list] = {}

    total_files = sum(
        len(list((base / cam).glob('*.[Mm][Pp]4')))
        for cam in cameras
        if (base / cam).is_dir()
    )

    with tqdm(total=total_files, desc='Scanning', unit='file', ncols=80) as pbar:
        for cam in cameras:
            cam_dir = base / cam
            if not cam_dir.is_dir():
                tqdm.write(f'  [!] {cam}: folder not found – skipping')
                continue
            pbar.set_description(f'Scanning {cam}')
            videos = scan_camera(cam_dir)
            pbar.update(len(list(cam_dir.glob('*.[Mm][Pp]4'))))
            if not videos:
                tqdm.write(f'  [!] {cam}: no valid .mp4 files found – skipping')
                continue
            all_videos[cam] = videos
            t0, t1 = videos[0][0], videos[-1][1]
            tqdm.write(
                f'  [+] {cam}: {len(videos)} file(s)  '
                f'[{t0.strftime("%Y-%m-%d %H:%M:%S")} → {t1.strftime("%H:%M:%S")}]'
            )

    if not all_videos:
        log('Error: no valid camera data found.')
        sys.exit(1)

    # ── 4. Compute common time window ────────────────────────────────────────
    log()
    t_start, t_end = common_window(all_videos)
    duration = (t_end - t_start).total_seconds()
    log(f'Common window : {t_start}  →  {t_end}')
    log(f'Duration      : {duration:.1f}s  ({duration / 60:.1f} min)')

    if t_start >= t_end:
        log('Error: no common overlapping time window found across cameras.')
        sys.exit(1)

    # ── 5. Build per-camera timelapses ───────────────────────────────────────
    log()
    log(f'Building {len(all_videos)} timelapse(s)...')

    # Estimate output frames: source_duration × 25fps / frame_skip
    total_frames = max(1, int(duration * 25 / args.frame_skip))

    success = []
    failed  = []

    with tqdm(total=len(all_videos), desc='Cameras', unit='cam', ncols=80) as pbar:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    process_camera,
                    cam, videos, t_start, t_end, out_dir,
                    args.speed, args.frame_skip, args.no_label,
                    args.threads, args.preset, use_gpu, pbar, total_frames,
                ): cam
                for cam, videos in all_videos.items()
            }
            for future in as_completed(futures):
                cam, ok, msg = future.result()
                if ok:
                    tqdm.write(f'  [+] {cam}  →  {msg}')
                    success.append(cam)
                else:
                    tqdm.write(f'  [!] {cam} FAILED\n    {msg}')
                    failed.append(cam)

    elapsed = time.monotonic() - wall_start
    log()
    log(SEP)
    log(f'Done!  {len(success)} timelapse(s) saved to: {out_dir.resolve()}')
    if failed:
        log(f'Failed cameras : {", ".join(failed)}')
    log(f'Total time     : {elapsed:.1f}s  ({elapsed / 60:.1f} min)')
    log(SEP)


if __name__ == '__main__':
    main()
