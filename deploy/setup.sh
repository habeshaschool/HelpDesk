#!/usr/bin/env bash
# HelpDesk deploy — Ubuntu 24.04, idempotent (safe to re-run).
# Run as root after writing /etc/helpdesk.env:
#   bash deploy/setup.sh
set -euo pipefail

APP_DIR=/opt/helpdesk
REPO=https://github.com/habeshaschool/HelpDesk.git

apt-get update
apt-get install -y python3-venv git ufw sqlite3

# cloudflared repo — the VPS keeps the same tunnel as the laptop;
# no inbound web ports are needed at all
install -d /usr/share/keyrings
curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg \
    -o /usr/share/keyrings/cloudflare-main.gpg
echo "deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] \
https://pkg.cloudflare.com/cloudflared $(lsb_release -cs) main" \
    > /etc/apt/sources.list.d/cloudflared.list
apt-get update && apt-get install -y cloudflared

[ -f /etc/helpdesk.env ] || {
    echo "write /etc/helpdesk.env first (LLM_API_KEY, TG_TOKEN," \
         "SUPER_ADMIN, SUPER_ADMIN_PASSWORD)"; exit 1; }

[ -d "$APP_DIR/.git" ] || git clone "$REPO" "$APP_DIR"
cd "$APP_DIR"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt

cp deploy/helpdesk-api.service deploy/helpdesk-bot.service \
    /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now helpdesk-api helpdesk-bot

# only SSH inbound — the tunnel carries web traffic outbound
ufw allow 22/tcp
ufw --force enable

echo "done — then: cloudflared service install <TUNNEL_TOKEN>"
systemctl status helpdesk-api --no-pager | head -4
