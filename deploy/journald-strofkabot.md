# Limit journal disk use on Fedora

These are manual host operations. The persistent journal limit applies across
services. Vacuuming permanently removes old archived logs, so save any logs
needed for incident review first. Inspect any existing `size.conf` before
replacing it.

## Set the persistent journal budget and reclaim space

```bash
sudo journalctl --disk-usage
sudo install -d /etc/systemd/journald.conf.d
printf '%s\n' '[Journal]' 'SystemMaxUse=1G' | sudo tee /etc/systemd/journald.conf.d/size.conf
sudo systemctl restart systemd-journald
sudo journalctl --rotate --vacuum-size=1G
sudo journalctl --disk-usage
```

## Try a one-time user vacuum as endi

```bash
journalctl --user --disk-usage
journalctl --user --vacuum-size=200M
journalctl --user --disk-usage
```

The 200M target is a one-time cleanup request. `--user` filters entries for
reading and does not establish a separate per-user storage quota. Fedora may
deny deletion of journal files managed by the system. If that happens, use
the host-wide procedure above. Avoid adding sudo to the 200M command because
it could remove other services' history. Disk usage includes active files,
which [journalctl vacuuming](https://man7.org/linux/man-pages/man1/journalctl.1.html)
leaves in place.
