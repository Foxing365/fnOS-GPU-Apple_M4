#!/bin/sh
set -eu
base=${FNOS_APPLE_BASE:-/root/fnos-apple-accel}
. "$base/boot.env"
test "$(hostname)" = "$LAB_HOSTNAME"
worker=/usr/trim/lib/ai_manager/com.trim.img2vec/cp311/img2vec.bin
launcher=$base/smart/launch.sh
case "${1:-}" in
    start)
        if mountpoint -q "$worker"; then
            test "$worker" -ef "$launcher"
        elif cmp -s "$worker" "$base/smart/img2vec.bin"; then
            mount --bind "$launcher" "$worker"
        else
            echo "Smart Photos worker changed. Keeping the installed fnOS worker." >&2
            exit 1
        fi ;;
    stop)
        if mountpoint -q "$worker" && test "$worker" -ef "$launcher"; then
            umount "$worker"
        fi ;;
    *) exit 2 ;;
esac
