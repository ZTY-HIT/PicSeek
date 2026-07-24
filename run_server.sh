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

activate_conda() {
    [ "$CONDA_DEFAULT_ENV" = "m2-encoder" ] && return 0
    if command -v conda &>/dev/null; then
        conda activate m2-encoder 2>/dev/null && return 0
    fi
    for candidate in \
        "$HOME/anaconda3/etc/profile.d/conda.sh" \
        "$HOME/miniconda3/etc/profile.d/conda.sh" \
        "/usr/bestv/zhangtianyi/miniconda3/etc/profile.d/conda.sh" \
        "/opt/conda/etc/profile.d/conda.sh"; do
        if [ -f "$candidate" ]; then
            source "$candidate"
            conda activate m2-encoder 2>/dev/null && return 0
        fi
    done
    return 1
}

start() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if kill -0 "$PID" 2>/dev/null; then
            warn "PicSeek already running (PID $PID)"
            return 1
        fi
        rm -f "$PID_FILE"
    fi

    activate_conda || { error "conda activate m2-encoder failed"; exit 1; }

    mkdir -p "$LOG_DIR"
    cd "$APP_DIR"

    info "Starting PicSeek v2.1 on ${HOST}:${PORT} ..."
    nohup uvicorn app:app --host "$HOST" --port "$PORT" --log-level info \
        >> "$LOG_DIR/picseek.log" 2>&1 &
    echo $! > "$PID_FILE"
    sleep 5

    PID=$(cat "$PID_FILE")
    if kill -0 "$PID" 2>/dev/null; then
        info "Started (PID $PID)"
        info "  UI:     http://localhost:${PORT}/"
        info "  Docs:   http://localhost:${PORT}/docs"
        info "  Health: http://localhost:${PORT}/api/v1/health"
    else
        error "Start failed, check: $LOG_DIR/picseek.log"
        rm -f "$PID_FILE"
        exit 1
    fi
}

stop() {
    if [ ! -f "$PID_FILE" ]; then
        warn "Not running"
        return 0
    fi
    PID=$(cat "$PID_FILE")
    info "Stopping PicSeek (PID $PID)..."
    kill "$PID" 2>/dev/null
    sleep 2
    kill -0 "$PID" 2>/dev/null && kill -9 "$PID" 2>/dev/null
    rm -f "$PID_FILE"
    info "Stopped"
}

status() {
    if [ ! -f "$PID_FILE" ]; then
        warn "PicSeek not running"
        return 0
    fi
    PID=$(cat "$PID_FILE")
    if kill -0 "$PID" 2>/dev/null; then
        info "PicSeek running (PID $PID), port $PORT"
        info "  UI: http://localhost:${PORT}/"
    else
        warn "PID file exists but process dead"
        rm -f "$PID_FILE"
    fi
}

case "${1:-start}" in
    start)   start ;;
    stop)    stop ;;
    restart) stop; sleep 2; start ;;
    status)  status ;;
    *)       echo "Usage: bash run_server.sh [start|stop|restart|status]"; exit 1 ;;
esac