#!/usr/bin/env bash
set -u
CONF="$HOME/agent/game_dir.conf"; LOG=/tmp/nier_game_launch.log; STAMP=/tmp/nier_launch.stamp
GAME_DIR=""; [ -f "$CONF" ] && . "$CONF"
if [ -z "$GAME_DIR" ]; then
  for p in $(pgrep -f 'NieRAutomata\.exe' || true); do
    d=$(readlink "/proc/$p/cwd" 2>/dev/null) || continue
    [ -f "$d/NieRAutomata.exe" ] && { printf 'GAME_DIR=%q\n' "$d" > "$CONF"; GAME_DIR="$d"; break; }
  done
fi
pgrep -f 'NieRAutomata\.exe' >/dev/null 2>&1 && { echo "[game_cmd $(date +%H:%M:%S)] already running — no new instance" >> "$LOG"; exit 0; }
if [ -f "$STAMP" ] && [ $(( $(date +%s) - $(cat "$STAMP" 2>/dev/null||echo 0) )) -lt 180 ]; then exit 0; fi
[ -n "$GAME_DIR" ] && [ -f "$GAME_DIR/NieRAutomata.exe" ] || { echo "[game_cmd] GAME_DIR unknown" >> "$LOG"; exit 1; }
date +%s > "$STAMP"; cd "$GAME_DIR" || exit 1
echo "[game_cmd $(date +%H:%M:%S)] launching from $GAME_DIR" >> "$LOG"
DISPLAY="${DISPLAY:-:0}" WINEDLLOVERRIDES="dinput8=n,b;winewayland.drv=d" nohup wine NieRAutomata.exe >> "$LOG" 2>&1 &
