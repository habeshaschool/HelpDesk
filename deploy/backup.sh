#!/usr/bin/env bash
# Nightly sqlite backup → R2/B2 via rclone (remote name 'b2').
# One-time: rclone config   (R2 is S3-compatible — free 10GB)
# Cron:     17 3 * * * /opt/helpdesk/deploy/backup.sh
set -euo pipefail

DB=${1:-/opt/helpdesk/app.db}
TS=$(date +%Y%m%d_%H%M%S)

sqlite3 "$DB" ".backup '/tmp/app-$TS.db'"
rclone copy "/tmp/app-$TS.db" b2:helpdesk-backups/
rclone delete --min-age 14d b2:helpdesk-backups/ || true
rm -f "/tmp/app-$TS.db"
