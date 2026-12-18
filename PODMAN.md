# Running Llumi on Fedora

Use the `endi` account and run commands from `~/strofkabot` on the server.
The Quadlet uses absolute paths under `/home/endi`. Rootless Podman maps the
default container user to the host account so the bot can write to the
bind mount at `/app/data`. Keep `.env` private and ensure `data/` contains
the database, attachments and tracked YAML files. The image contains no data.

## Prepare a release

On a development machine with network access, edit `requirements.in` for
runtime dependencies and `requirements-dev.in` for test and lint tools.
Run `./deploy/lock_requirements.sh` with uv and commit both generated
`.txt` files together. Keep the Ruff version in `.pre-commit-config.yaml`
in sync with `requirements-dev.in`. The build needs the runtime pins and
CI needs the development pins.

## Install or update the Quadlet

The existing server already has a local image. On a new host, enable lingering
with `loginctl enable-linger endi` and build the first image with
`podman build -t strofkabot:latest .` before the first start. Subsequent
deploys require an existing `:latest` for rollback.

```bash
cd ~/strofkabot
mkdir -p ~/.config/containers/systemd
cp deploy/strofkabot.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user restart strofkabot
systemctl --user status strofkabot
```

Repeat after Quadlet changes. The service limits memory to 3 GiB. Podman
allows 30 seconds for shutdown within systemd's 60-second timeout. Repeated
failures increase the restart delay from 30 seconds to 10 minutes over six
steps on systemd 254 or newer.

The bot schedules its daily scan. Once that version is running, use
`crontab -e` to remove only `0 5 * * * podman restart strofkabot`.
Check with `crontab -l`. No daily restart is needed.

## Deploy and roll back

CI deploys a successful push to main. For a manual update, check
`git status --short --branch` first. Continue only on a clean `main`.
If SQLite sidecars appear as untracked files, exclude the confirmed runtime
paths (such as `/data/db.sqlite3-wal` and `/data/db.sqlite3-shm`) in the
server's `.git/info/exclude`. Never delete live database files to clean Git.

```bash
cd ~/strofkabot && git fetch origin main && git merge --ff-only origin/main && ./deploy.sh
```

The script refuses local changes. It builds `:new` while the current bot runs.
A build failure leaves the service running. After a successful build it saves
`:latest` as `:previous`, promotes the new image and restarts the service.
It checks the journal for `Logged in as` for up to 90 seconds, then prunes
dangling images only on success.

On a restart failure or login timeout, inspect the last 40 lines printed by
the script. Roll back **before retrying deployment** if you need the old
image. A new deployment replaces `:previous`.

```bash
./deploy/rollback.sh
journalctl --user -u strofkabot -n 40 -f
```

Confirm a fresh login. Rollback retags the previous image and restarts the
service. The Git checkout, mounted data, secrets and installed units stay
unchanged.

## Logs and service control

```bash
systemctl --user status strofkabot
journalctl --user -u strofkabot -f
podman logs --tail 40 strofkabot
systemctl --user stop strofkabot
systemctl --user start strofkabot
```

See [journal limits and cleanup](deploy/journald-strofkabot.md) for manual
host maintenance. Deployments never change journal settings.

## Weekly backups

The host needs Python 3 with SQLite, Git and tar. Each uncompressed archive
in `~/backups/` includes a checked SQLite online snapshot, a Git bundle of all
refs and the rest of `data/`, excluding live database files, `vector_store/bm25_index`
and `vector_store/nonexistent.pkl`. Plain tar avoids spending CPU on JPEGs.
Only SQLite has snapshot consistency. Other files can change during archiving.
Back up `.env` separately in a secure location.

Allow space for three completed archives, a fourth in progress, the temporary
database and bundle, and any legacy archives. The backup checks database
integrity and lists the completed tar before renaming it and rotating old
archives. The timer catches up after downtime.

### Replace the old backup job

On the existing server, disable the old timer and wait for any active backup
to finish. Skip this step on a new host.

```bash
systemctl --user disable --now strofkabot-backup.timer
systemctl --user show strofkabot-backup.service -p ActiveState
```

Replace the old units of the same names. The service now runs
`~/strofkabot/deploy/strofkabot-backup.sh` directly.

```bash
mkdir -p ~/.config/systemd/user
cp deploy/strofkabot-backup.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start strofkabot-backup.service
journalctl --user -u strofkabot-backup.service -n 30
```

After the first successful run, enable the timer and remove the obsolete
`~/backups/strofkabot-backup.sh`. Keep the legacy archive until a restore
check succeeds.

```bash
systemctl --user enable --now strofkabot-backup.timer
systemctl --user list-timers strofkabot-backup.timer
```

### Optional second destination

For protection from disk failure, install rsync and use a private destination
on another disk or host. Run `systemctl --user edit strofkabot-backup.service`
and set a reachable rsync directory, for example

```ini
[Service]
Environment=STROFKABOT_BACKUP_MIRROR=/mnt/backup/strofkabot/
```

Ensure the destination is mounted and writable. Remote targets need
noninteractive access. Run the service again and verify the copy. The mirror
receives each new archive and needs its own retention policy. A mirror failure
marks the service failed and leaves the verified local archive available.

### Check a restore without touching live data

Use the path printed in the backup journal. Extract into a private temporary
directory with enough free space. Expect a verified bundle and `ok` from SQLite.

```bash
archive="$HOME/backups/strofkabot-backup-YYYYMMDDTHHMMSSZ.tar"  # replace timestamp
restore=$(mktemp -d)
tar -xf "$archive" -C "$restore"
git bundle verify "$restore/strofkabot.bundle"
python3 -c 'import sqlite3, sys; print(sqlite3.connect("file:" + sys.argv[1] + "?mode=ro", uri=True).execute("PRAGMA integrity_check").fetchone()[0])' "$restore/data/db.sqlite3"
```

Inspect the restored files and remove the temporary copy after checking it.
