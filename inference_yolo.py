"""
Inferencia YOLOv8 para deteccao de componente invertido em PCB.
Otimizado para CPU — suporta frame-skip, tamanho de entrada configuravel e saida .mp4.

Uso:
    # Video (salva mp4 com deteccoes)
    python inference_yolo.py --source video.mp4 --weights best.pt

    # Video mais rapido na CPU (pula frames, resolucao menor)
    python inference_yolo.py --source video.mp4 --weights best.pt --skip 3 --imgsz 320

    # Imagem unica
    python inference_yolo.py --source imagem.jpg --weights best.pt

    # Pasta de imagens (salva mp4 slideshow + imagens individuais)
    python inference_yolo.py --source frames/ --weights best.pt

    # Webcam
    python inference_yolo.py --source 0 --weights best.pt --skip 2 --no-open
"""

import argparse
import os
import platform
import subprocess
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# ─── Cores por classe ──────────────────────────────────────────────────────────
CLASS_COLORS = {
    0: (0, 210, 0),   # correto   → verde
    1: (0, 0, 220),   # invertido → vermelho
}
DEFAULT_COLOR = (180, 180, 180)


def get_color(cls_id):
    return CLASS_COLORS.get(int(cls_id), DEFAULT_COLOR)


def open_file(path, no_open=False):
    """Abre o arquivo com o visualizador padrao do sistema."""
    if no_open:
        return
    path = str(path)
    system = platform.system()
    try:
        if system == "Linux":
            subprocess.Popen(["xdg-open", path])
        elif system == "Darwin":
            subprocess.Popen(["open", path])
        elif system == "Windows":
            os.startfile(path)
    except Exception as e:
        print(f"  [AVISO] Nao foi possivel abrir automaticamente: {e}")
        print(f"  Abra manualmente: {path}")


def _open_codec(out_path, fps, w, h):
    """Tenta avc1 (H.264), cai para mp4v se nao disponivel."""
    for fourcc_str in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        if writer.isOpened():
            print(f"  [INFO] Codec: {fourcc_str}")
            return writer
    raise RuntimeError("[ERRO] Nenhum codec MP4 disponivel (avc1/mp4v).")


def _fmt_eta(seconds):
    """Formata segundos em string legivel."""
    seconds = int(seconds)
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


# ─── Desenho das deteccoes ─────────────────────────────────────────────────────


def draw_detections(frame, results, conf_threshold):
    boxes = results[0].boxes
    names = results[0].names
    h, w = frame.shape[:2]
    total = 0
    invertidos = 0

    for box in boxes:
        conf = float(box.conf)
        if conf < conf_threshold:
            continue

        cls_id = int(box.cls)
        label = names[cls_id]
        color = get_color(cls_id)
        total += 1

        if "invert" in label.lower():
            invertidos += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        thickness = 3 if "invert" in label.lower() else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Label com fundo
        text = f"{label}  {conf:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        (tw, th), baseline = cv2.getTextSize(text, font, scale, 2)
        pad = 4
        cv2.rectangle(
            frame,
            (x1, y1 - th - baseline - pad * 2),
            (x1 + tw + pad * 2, y1),
            color,
            -1,
        )
        cv2.putText(
            frame,
            text,
            (x1 + pad, y1 - baseline - pad),
            font,
            scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Icone de alerta no centro para invertido
        if "invert" in label.lower():
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.putText(
                frame,
                "!",
                (cx - 8, cy + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 0, 220),
                4,
                cv2.LINE_AA,
            )

    _draw_status(frame, total, invertidos)
    return frame, total, invertidos


def _draw_detections_cached(frame, cached_results, conf_threshold):
    """Redesenha deteccoes em cache (frames pulados) sem rodar inferencia."""
    return draw_detections(frame, cached_results, conf_threshold)


def _draw_status(frame, total, invertidos):
    if total > 0 and invertidos == 0:
        status, status_col = "OK", (0, 200, 0)
    elif invertidos > 0:
        status, status_col = "ERRO - COMPONENTE INVERTIDO", (0, 0, 220)
    else:
        status, status_col = "SEM DETECCAO", (160, 160, 160)

    lines = [
        (f"Deteccoes : {total}", (220, 220, 220)),
        (f"Invertidos: {invertidos}", (220, 220, 220)),
        (f"Status    : {status}", status_col),
    ]
    pad, lh = 10, 26
    panel_h = lh * len(lines) + pad * 2
    panel_w = max(len(l[0]) for l in lines) * 11 + pad * 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    for i, (text, col) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (pad + 8, pad + 8 + (i + 1) * lh),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            col,
            2,
            cv2.LINE_AA,
        )


# ─── Imagens ───────────────────────────────────────────────────────────────────


def run_images(model, source, conf, imgsz, output_dir, no_open):
    source = Path(source)
    files = sorted(source.iterdir()) if source.is_dir() else [source]
    files = [f for f in files if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]

    if not files:
        print("[ERRO] Nenhuma imagem encontrada.")
        return

    print(f"\n[INFO] {len(files)} imagem(ns) encontrada(s).\n")

    # Prepara writer de slideshow MP4
    first = cv2.imread(str(files[0]))
    h, w = first.shape[:2] if first is not None else (480, 640)
    slideshow_path = output_dir / "result_images.mp4"
    writer = _open_codec(slideshow_path, 5, w, h)

    t_start = time.time()
    for idx, img_path in enumerate(files, 1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"  [SKIP] Nao foi possivel ler: {img_path.name}")
            continue

        results = model(frame, imgsz=imgsz, device="cpu", verbose=False)
        frame, total, invertidos = draw_detections(frame, results, conf)

        # Escreve no slideshow
        out_h, out_w = frame.shape[:2]
        if (out_w, out_h) != (w, h):
            frame_resized = cv2.resize(frame, (w, h))
            writer.write(frame_resized)
        else:
            writer.write(frame)

        status = (
            "OK"
            if (total > 0 and invertidos == 0)
            else ("ERRO" if invertidos > 0 else "SEM_DETECCAO")
        )
        out_name = f"result_{img_path.stem}_{status}{img_path.suffix}"
        out_path = output_dir / out_name
        cv2.imwrite(str(out_path), frame)

        elapsed = time.time() - t_start
        fps_r = idx / elapsed
        eta = (len(files) - idx) / fps_r if fps_r > 0 else 0
        print(
            f"  [{idx:03d}/{len(files)}] {img_path.name:<40} "
            f"det={total} inv={invertidos} [{status}]  ETA {_fmt_eta(eta)}"
        )

        open_file(out_path, no_open)
        if len(files) > 1:
            time.sleep(0.3)

    writer.release()
    print(f"\n[CONCLUIDO] Imagens em  : {output_dir.resolve()}")
    print(f"[CONCLUIDO] Slideshow   : {slideshow_path.resolve()}")
    open_file(slideshow_path, no_open)


# ─── Video / Webcam ────────────────────────────────────────────────────────────


def run_video(model, source, conf, imgsz, skip, output_dir, no_open):
    src = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        print(f"[ERRO] Nao foi possivel abrir: {source}")
        return

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    is_webcam = str(source).isdigit()

    out_path = output_dir / "result_video.mp4"
    writer = _open_codec(out_path, fps_in, w, h)

    print(f"\n[INFO] Video         : {w}x{h} @ {fps_in:.1f} fps")
    print(f"[INFO] Inferencia    : imgsz={imgsz}  skip={skip}  device=cpu")
    if total_frames:
        print(f"[INFO] Total frames  : {total_frames}")
    print(f"[INFO] Saida         : {out_path}")
    print("Pressione CTRL+C para parar.\n")

    frame_n = 0
    infer_n = 0
    cached_results = None
    last_total = 0
    last_inv = 0
    t_start = time.time()
    t_prev = t_start

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if not is_webcam:
                    print("[INFO] Fim do video.")
                break
            frame_n += 1

            run_inference = (frame_n % skip == 1) or (skip == 1)

            if run_inference or cached_results is None:
                cached_results = model(frame, imgsz=imgsz, device="cpu", verbose=False)
                infer_n += 1

            frame, last_total, last_inv = draw_detections(frame, cached_results, conf)

            # FPS real (de gravacao, nao de inferencia)
            t_now = time.time()
            fps_write = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now

            fps_infer = infer_n / max(t_now - t_start, 1e-6)
            cv2.putText(
                frame,
                f"FPS inf: {fps_infer:.1f}  Frame: {frame_n}",
                (w - 260, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (200, 200, 200),
                2,
            )

            writer.write(frame)

            if frame_n % 10 == 0:
                elapsed = t_now - t_start
                status = (
                    "OK"
                    if (last_total > 0 and last_inv == 0)
                    else ("ERRO" if last_inv > 0 else "SEM_DET")
                )
                if total_frames:
                    eta = (total_frames - frame_n) / max(fps_write, 1e-6)
                    eta_str = f"ETA {_fmt_eta(eta)}"
                    prog = f"Frame {frame_n:06d}/{total_frames}"
                else:
                    eta_str = f"elapsed {_fmt_eta(elapsed)}"
                    prog = f"Frame {frame_n:06d}"

                print(
                    f"  {prog} | inf {fps_infer:.1f} fps | "
                    f"det={last_total} inv={last_inv} [{status}] | {eta_str}"
                )

    except KeyboardInterrupt:
        print("\n[INFO] Interrompido pelo usuario.")

    cap.release()
    writer.release()

    print(f"\n[CONCLUIDO] Video salvo em: {out_path.resolve()}")
    open_file(out_path, no_open)


# ─── Main ──────────────────────────────────────────────────────────────────────


def main(args):
    # Otimizacoes OpenCV para CPU
    cv2.setUseOptimized(True)
    cv2.setNumThreads(os.cpu_count() or 4)

    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"[ERRO] Pesos nao encontrados: {weights.resolve()}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[INFO] Carregando modelo : {weights}")
    model = YOLO(str(weights))
    print(f"[INFO] Classes           : {model.names}")
    print(f"[INFO] Confianca minima  : {args.conf:.0%}")
    print(f"[INFO] Tamanho entrada   : {args.imgsz}px")
    print(f"[INFO] Frame skip        : {args.skip}")
    print(f"[INFO] Saida             : {output_dir.resolve()}")

    source = args.source
    is_video = str(source).isdigit() or Path(source).suffix.lower() in {
        ".mp4", ".avi", ".mov", ".mkv", ".webm",
    }

    if is_video:
        run_video(model, source, args.conf, args.imgsz, args.skip, output_dir, args.no_open)
    else:
        run_images(model, source, args.conf, args.imgsz, output_dir, args.no_open)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inferencia YOLOv8 — Deteccao PCB (otimizado para CPU)"
    )
    parser.add_argument(
        "--source", required=True,
        help="Imagem, pasta, video ou webcam (ex: 0)"
    )
    parser.add_argument(
        "--weights", required=True,
        help="Caminho para o best.pt treinado"
    )
    parser.add_argument(
        "--conf", type=float, default=0.5,
        help="Confianca minima (padrao: 0.5)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Tamanho da entrada de inferencia em pixels (padrao: 640). "
             "Valores menores (ex: 320, 416) aceleram muito na CPU."
    )
    parser.add_argument(
        "--skip", type=int, default=1,
        help="Rodar inferencia a cada N frames (padrao: 1 = todos). "
             "Ex: --skip 3 acelera ~3x, reutilizando deteccoes nos frames pulados."
    )
    parser.add_argument(
        "--output", default="resultados",
        help="Pasta de saida (padrao: resultados/)"
    )
    parser.add_argument(
        "--no-open", dest="no_open", action="store_true",
        help="Nao abrir o resultado automaticamente apos processar"
    )
    args = parser.parse_args()

    if args.skip < 1:
        parser.error("--skip deve ser >= 1")

    main(args)
