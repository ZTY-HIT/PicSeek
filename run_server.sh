#!/bin/bash
# PicSeek v2.1 - Server startup script
# Usage: bash run_server.sh [start|stop|restart|status]

set -e
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$APP_DIR/.picseek.pid"
LOG_DIR="$APP_DIR/logs"
HOST="0.0.0.0"
PORT="${PICSEEK_PORT:-8080}"

info()  { echo "[INFO]  $*"; }
warn()  { echo "[WARN]  $*"; }
error() { echo "[ERROR] $*"; }

start() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if kill -0 "$PID" 2>/dev/null; then
            warn "PicSeek already running (PID $PID)"; return 1
        fi
    fi
    if ! command -v conda &>/dev/null; then
        [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ] && source "$HOME/anaconda3/etc/profile.d/conda.sh"
    fi
    conda activate m2-encoder 2>/dev/null || { error "conda activate failed"; exit 1; }
    mkdir -p "$LOG_DIR"
    info "Starting PicSeek v2.1 on ${HOST}:${PORT} ..."
    cd "$APP_DIR"
    nohup uvicorn app:app --host "$HOST" --port "$PORT" --log-level info >> "$LOG_DIR/picseek.log" 2>&1 &
    echo $! > "$PID_FILE"
    sleep 2
    PID=$(cat "$PID_FILE")
    if kill -0 "$PID" 2>/dev/null; then
        info "Started (PID $PID)"
        info "  API docs: http://localhost:${PORT}/docs"
        info "  Health:   http://localhost:${PORT}/api/v1/health"
    else
        error "Start failed, check: $LOG_DIR/picseek.log"
        rm -f "$PID_FILE"; exit 1
    fi
}

stop() {
    [ ! -f "$PID_FILE" ] && { warn "Not running"; return 0; }
    PID=$(cat "$PID_FILE")
    info "Stopping PicSeek (PID $PID)..."
    kill "$PID" 2>/dev/null; sleep 1
    kill -0 "$PID" 2>/dev/null && kill -9 "$PID"
    rm -f "$PID_FILE"
    info "Stopped"
}

status() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if kill -0 "$PID" 2>/dev/null; then
            info "PicSeek running (PID $PID), port $PORT"
        else
            warn "PID file exists but process dead"; rm -f "$PID_FILE"
        fi
    else
        warn "PicSeek not running"
    fi
}

case "${1:-start}" in
    start)   start ;;
    stop)    stop ;;
    restart) stop; sleep 1; start ;;
    status)  status ;;
    *)       echo "Usage: bash run_server.sh [start|stop|restart|status]"; exit 1 ;;
esac