# Podman Container Setup

The bot runs as a rootless Podman container managed by systemd via Quadlet.

## Files

- `Containerfile` - Container image definition
- `deploy/strofkabot.container` - Quadlet unit file (installed to `~/.config/containers/systemd/`)
- `.containerignore` - Files excluded from the image

## Commands

### Service Management
```bash
systemctl --user status strofkabot     # Check status
systemctl --user start strofkabot      # Start
systemctl --user stop strofkabot       # Stop
systemctl --user restart strofkabot    # Restart
```

### Logs
```bash
journalctl --user -u strofkabot -f     # Follow systemd logs
podman logs strofkabot                 # Container logs
podman logs -f strofkabot              # Follow container logs
```

### Rebuild After Code Changes
```bash
systemctl --user stop strofkabot
podman build -t strofkabot .
systemctl --user start strofkabot
```

### Debug / Manual Run
```bash
# Run interactively (stop service first)
systemctl --user stop strofkabot
podman run -it --rm --env-file .env -v ./data:/app/data:Z strofkabot

# Run with debug logging
podman run -it --rm --env-file .env -v ./data:/app/data:Z strofkabot python strofkabot/llumi.py --log-level DEBUG
```

### Install or update the Quadlet (systemd 254+)
```bash
mkdir -p ~/.config/containers/systemd
cp deploy/strofkabot.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user restart strofkabot
```

## Initial Setup (already done)

```bash
# Build image
podman build -t strofkabot .

# Create quadlet directory and install
mkdir -p ~/.config/containers/systemd
cp deploy/strofkabot.container ~/.config/containers/systemd/

# Enable user services to run without login
loginctl enable-linger $USER

# Reload and start
systemctl --user daemon-reload
systemctl --user start strofkabot
```

## Data Persistence

The `data/` directory is mounted as a volume, so the SQLite database persists across container rebuilds.

## Weekly backups

Run as `endi` from `~/strofkabot`. Check that the old backup service is idle
before replacing its units. The copies below replace the old service and timer
of the same names. The new service executes the repository script directly.

```bash
systemctl --user disable --now strofkabot-backup.timer
systemctl --user status strofkabot-backup.service
mkdir -p ~/.config/systemd/user
cp deploy/strofkabot-backup.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start strofkabot-backup.service
journalctl --user -u strofkabot-backup.service -n 30
systemctl --user enable --now strofkabot-backup.timer
systemctl --user list-timers strofkabot-backup.timer
```

After checking the first new archive, remove the obsolete
`~/backups/strofkabot-backup.sh`. Keep the last legacy archive until you
have tested a restore. A missed weekly run catches up when the timer resumes.
