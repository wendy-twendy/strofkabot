#!/usr/bin/env bash
set -euo pipefail
umask 077
export LC_ALL=C

repo="$HOME/strofkabot"
dest="$HOME/backups"
step="prepare backup directory"
trap 'echo "Backup failed after ${SECONDS}s: $step (exit $?). See the error above." >&2' ERR
echo "Starting strofkabot backup at $(date -u) in $dest..."
mkdir -p "$dest"
work=$(mktemp -d "$dest/.strofkabot.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/data"
archive="$dest/strofkabot-backup-$(date -u +%Y%m%dT%H%M%SZ).tar"
part="$work/$(basename "$archive").part"

step="snapshot and check SQLite database"
echo "Copying the live database and running integrity_check..."
python3 - "$repo/data/db.sqlite3" "$work/data/db.sqlite3" <<'PY'
import sqlite3
import sys
from pathlib import Path

source = sqlite3.connect(Path(sys.argv[1]).as_uri() + "?mode=ro", uri=True)
copy = sqlite3.connect(sys.argv[2])
source.backup(copy, pages=1024)
source.close()
if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
    sys.exit("SQLite integrity_check failed on the snapshot")
copy.close()
PY
du -h "$work/data/db.sqlite3"

step="create and verify Git bundle"
echo "Bundling all Git refs..."
git -C "$repo" bundle create "$work/strofkabot.bundle" --all
git -C "$repo" bundle verify "$work/strofkabot.bundle" >/dev/null
du -h "$work/strofkabot.bundle"

step="archive data, database snapshot and code"
echo "Archiving data without recompressing attachments..."
tar -cf "$part" --exclude='data/db.sqlite3*' \
    --exclude='data/history_search.sqlite3*' \
    --exclude='data/vector_store/bm25_index' \
    --exclude='data/vector_store/nonexistent.pkl' -C "$repo" data
# Append separately so the live database exclusion cannot skip the snapshot.
tar -rf "$part" -C "$work" data/db.sqlite3 strofkabot.bundle

step="verify and publish archive"
echo "Checking the archive before publishing..."
tar -tf "$part" >/dev/null
mv -- "$part" "$archive"
du -h "$archive"

step="rotate completed backups"
echo "Keeping the newest three local backups..."
shopt -s nullglob
archives=("$dest"/strofkabot-backup-????????T??????Z.tar)
for ((i=0; i < ${#archives[@]} - 3; i++)); do
    echo "Removing ${archives[i]}..."
    rm -- "${archives[i]}"
done

if [[ -n ${STROFKABOT_BACKUP_MIRROR:-} ]]; then
    echo "Mirroring the verified archive with rsync..."
    if ! rsync -a -- "$archive" "$STROFKABOT_BACKUP_MIRROR" 2>/dev/null; then
        echo "Mirror failed after ${SECONDS}s. Check rsync, target access and free space. Local backup retained." >&2
        exit 1
    fi
fi
echo "Backup finished at $(date -u) in ${SECONDS}s."
