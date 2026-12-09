#!/bin/sh
set -eu

base=/root/fnos-apple-accel
unit=/etc/systemd/system/fnos-apple-accel.service
dropin=/etc/systemd/system/ai_manager.service.d/fnos-apple-accel.conf
. "$base/boot.env"
test "$(hostname)" = "$LAB_HOSTNAME"
export FNOS_APPLE_BASE="$base" FNOS_APPLE_RUNTIME=/run/fnos-apple-accel

if test -x "$base/smart/rollback.sh"; then
    "$base/smart/rollback.sh"
fi
rm -f -- "$base/selected"
systemctl stop fnos-apple-accel.service
test -S /run/ai_manager_internal.sock
/bin/sh "$base/boot-helper.sh" restore-worker
rm -f -- "$unit" "$dropin"
systemctl daemon-reload
systemctl is-active ai_manager.service
