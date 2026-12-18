#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
step="check the Git worktree"
trap 'echo "Failed to $step (exit $?). See the error above." >&2' ERR
echo "Checking for local changes..."
changes=$(git status --porcelain --untracked-files=normal)
if [[ -n $changes ]]; then
    echo "Deploy refused: dirty worktree. Review git status and resolve local changes first." >&2
    exit 1
fi

echo "Building strofkabot:new while the current bot runs..."
if ! podman build -t strofkabot:new .; then
    echo "Build failed. The running service and latest image are unchanged." >&2
    exit 1
fi

step="preserve strofkabot:latest for rollback"
echo "Saving the current image as strofkabot:previous..."
podman tag strofkabot:latest strofkabot:previous
step="promote the new image"
echo "Tagging strofkabot:new as strofkabot:latest..."
podman tag strofkabot:new strofkabot:latest

# Mask configured credentials before forwarding journal entries to CI.
show_failure() {
    echo "Last 40 service log lines:" >&2
    journalctl --user -u strofkabot --no-pager -n 40 | awk '
        BEGIN {
            while ((getline entry < ".env") > 0) {
                if (entry !~ /^[^#=]*(TOKEN|KEY|SECRET|PASSWORD)[^=]*=/) continue
                sub(/^[^=]*=[[:space:]]*/, "", entry)
                sub(/[[:space:]]+(#.*)?$/, "", entry)
                gsub(/^["\047]|["\047]$/, "", entry)
                if (length(entry)) secrets[entry] = 1
            }
        }
        {
            for (value in secrets)
                if (index($0, value)) { print "[credential redacted]"; next }
            print
        }
    ' >&2 || echo "Could not read service logs." >&2
    echo "Roll back with:" >&2
    echo "podman tag strofkabot:previous strofkabot:latest && systemctl --user restart strofkabot" >&2
    exit 1
}

step="record the restart time"
echo "Restarting strofkabot..."
since=$(date -u '+%Y-%m-%d %H:%M:%S.%6N UTC')
if ! systemctl --user restart strofkabot; then
    echo "Service restart failed." >&2
    show_failure
fi

echo "Waiting up to 90 seconds for login..."
deadline=$((SECONDS + 90))
until journalctl --user -u strofkabot --since "$since" --no-pager | grep -F 'Logged in as' >/dev/null; do
    if (( SECONDS >= deadline )); then
        echo "No 'Logged in as' message within 90 seconds of restart." >&2
        show_failure
    fi
    sleep 1
done

step="prune dangling images after login"
echo "Login confirmed. Pruning dangling images only..."
podman image prune -f
echo "Deploy complete."
