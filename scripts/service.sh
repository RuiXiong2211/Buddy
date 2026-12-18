#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_LABEL="com.voice-agent.server"
BACKUP_LABEL="com.voice-agent.backup"
AGENTS_DIR="$HOME/Library/LaunchAgents"
LOG_DIR="$HOME/Library/Logs/voice-agent"
DOMAIN="gui/$(id -u)"
PORT=8766
PRINT_ONLY=0

usage() {
    echo "usage: service.sh [--port N] [--print] install|uninstall|start|stop|status|logs|install-backup|uninstall-backup" >&2
    exit 64
}

plist_path() { echo "$AGENTS_DIR/$1.plist"; }

resolve_uv() {
    local uv="${UV_BIN:-$(command -v uv || true)}"
    [ -n "$uv" ] || { echo "uv not found on PATH" >&2; exit 1; }
    echo "$uv"
}

python_for_render() {
    if [ -x "$REPO/.venv/bin/python" ]; then echo "$REPO/.venv/bin/python"; else echo python3; fi
}

render() {
    (cd "$REPO" && "$(python_for_render)" -m voice_agent.ops.launchd "$1" \
        --uv "$(resolve_uv)" --repo "$REPO" --home "$HOME" --port "$PORT")
}

is_loaded() { launchctl print "$DOMAIN/$1" >/dev/null 2>&1; }

write_plist() {
    local label="$1" target
    target="$(plist_path "$label")"
    if [ "$PRINT_ONLY" = 1 ]; then
        render "$label"
        return
    fi
    mkdir -p "$AGENTS_DIR" "$LOG_DIR"
    chmod 700 "$LOG_DIR"
    render "$label" > "$target.tmp"
    plutil -lint "$target.tmp" >/dev/null
    mv "$target.tmp" "$target"
    echo "wrote $target"
}

load() {
    local label="$1"
    is_loaded "$label" || launchctl bootstrap "$DOMAIN" "$(plist_path "$label")"
}

unload() {
    local label="$1"
    if is_loaded "$label"; then launchctl bootout "$DOMAIN/$label"; fi
}

remove_plist() {
    unload "$1"
    rm -f "$(plist_path "$1")"
    echo "removed $(plist_path "$1")"
}

cmd_status() {
    if ! is_loaded "$SERVER_LABEL"; then
        echo "$SERVER_LABEL: not loaded"
        return 0
    fi
    launchctl print "$DOMAIN/$SERVER_LABEL" | grep -E "^[[:space:]]*(state|pid|last exit code|runs) ="
}

cmd_logs() {
    mkdir -p "$LOG_DIR"
    touch "$LOG_DIR/server.out.log" "$LOG_DIR/server.err.log"
    exec tail -n 100 -f "$LOG_DIR/server.out.log" "$LOG_DIR/server.err.log"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        --print) PRINT_ONLY=1; shift ;;
        *) break ;;
    esac
done
[ "$#" -eq 1 ] || usage

case "$1" in
    install) write_plist "$SERVER_LABEL" ;;
    install-backup)
        write_plist "$BACKUP_LABEL"
        if [ "$PRINT_ONLY" = 0 ]; then unload "$BACKUP_LABEL"; load "$BACKUP_LABEL"; fi
        ;;
    uninstall) remove_plist "$SERVER_LABEL" ;;
    uninstall-backup) remove_plist "$BACKUP_LABEL" ;;
    start)
        [ -f "$(plist_path "$SERVER_LABEL")" ] || { echo "not installed; run install first" >&2; exit 1; }
        load "$SERVER_LABEL"
        launchctl kickstart "$DOMAIN/$SERVER_LABEL"
        ;;
    stop) unload "$SERVER_LABEL" ;;
    status) cmd_status ;;
    logs) cmd_logs ;;
    *) usage ;;
esac
