#!/bin/sh
set -eu
base=/root/fnos-apple-accel/smart
drop=/etc/systemd/system/ai_manager.service.d/fnos-smart-img2vec.conf
if test -e "$drop"; then
    cmp -s "$base/smart.conf" "$drop" || { echo "Smart drop-in changed; review it before rollback." >&2; exit 1; }
    rm -f -- "$drop"
fi
"$base/mount-smart.sh" stop
systemctl daemon-reload
