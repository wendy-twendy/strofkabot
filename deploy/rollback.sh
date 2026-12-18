#!/usr/bin/env bash
set -euo pipefail

step="restore the previous image"
trap 'echo "Failed to $step (exit $?). See the error above." >&2' ERR
echo "Restoring strofkabot:previous as strofkabot:latest..."
podman tag strofkabot:previous strofkabot:latest

step="restart the service"
echo "Restarting strofkabot..."
systemctl --user restart strofkabot
echo "Restarted. Check login with journalctl --user -u strofkabot -f"
