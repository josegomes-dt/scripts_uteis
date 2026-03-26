#!/bin/bash
# Wrapper que mantém o gravador rodando continuamente.
# Uso: nohup ./start_recorder.sh &

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$(which python3)"
SCRIPT="$SCRIPT_DIR/rstp_to_s3.py"
LOG="$SCRIPT_DIR/log/rtsp_recorder.log"
RESTART_DELAY=10

cd "$SCRIPT_DIR"

echo "$(date '+%Y-%m-%d %H:%M:%S') - Iniciando gravador..." | tee -a "$LOG"

while true; do
    "$PYTHON" "$SCRIPT"
    EXIT_CODE=$?

    # Código 0 = parada intencional via SIGTERM/SIGINT (pkill ou Ctrl+C)
    if [ $EXIT_CODE -eq 0 ] || [ $EXIT_CODE -eq 130 ] || [ $EXIT_CODE -eq 143 ]; then
        echo "$(date '+%Y-%m-%d %H:%M:%S') - Gravador encerrado intencionalmente (código $EXIT_CODE)." | tee -a "$LOG"
        break
    fi

    echo "$(date '+%Y-%m-%d %H:%M:%S') - Gravador caiu (código $EXIT_CODE). Reiniciando em ${RESTART_DELAY}s..." | tee -a "$LOG"
    sleep "$RESTART_DELAY"
done
