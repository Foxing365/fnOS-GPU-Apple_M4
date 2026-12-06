#!/bin/sh
set -eu

base=/root/fnos-apple-lab
runtime=/run/fnos-apple-lab
socket=/run/ai_manager_internal.sock
upstream=/run/ai_manager_internal.stock.sock
worker=/usr/trim/lib/ai_manager/com.trim.face_det/cp311/face_det.bin
launcher=$base/worker/bridge-launch.sh

. "$base/boot.env"
test "$(hostname)" = "$LAB_HOSTNAME"

case "${1:-}" in
    prepare-worker)
        if mountpoint -q "$worker"; then
            test "$worker" -ef "$launcher"
        elif cmp -s "$worker" "$base/worker/face_det.bin"; then
            mount --bind "$launcher" "$worker"
        else
            echo "Stock worker changed. Leaving native fnOS inference in place." >&2
            exit 1
        fi
        ;;
    restore-worker)
        if mountpoint -q "$worker" && test "$worker" -ef "$launcher"; then
            umount "$worker"
        fi
        ;;
    condition)
        mountpoint -q "$worker" && test "$worker" -ef "$launcher"
        ;;
    adopt-socket)
        for attempt in $(seq 1 24); do
            test ! -S "$socket" || break
            sleep 0.5
        done
        test -S "$socket"
        test ! -e "$upstream"
        getfacl -c -- "$socket" >"$runtime/socket.acl"
        mv -T -- "$socket" "$upstream"
        ;;
    relay)
        detector=${FNOS_APPLE_MODEL_KEYS%%,*}
        recognizer=${FNOS_APPLE_MODEL_KEYS#*,}
        exec /usr/bin/python3 -m fnos_apple_accel.manager \
            --listen "$socket" --upstream "$upstream" \
            --endpoint "$FNOS_APPLE_ENDPOINT" --token-file "$base/token" \
            --model-key "$detector" --model-key "$recognizer" \
            --selection-file "$base/selected" \
            --verified-unsupported-code "$FNOS_APPLE_REJECTION_CODE" \
            --verified-unsupported-message "$FNOS_APPLE_REJECTION_MESSAGE"
        ;;
    ready)
        for attempt in $(seq 1 24); do
            test ! -S "$socket" || break
            sleep 0.5
        done
        test -S "$socket"
        stat -c '%d:%i' -- "$socket" >"$runtime/relay.inode"
        setfacl --set-file="$runtime/socket.acl" "$socket"
        curl --silent --show-error --fail --max-time 3 --unix-socket "$socket" \
            http://localhost/v1/setting/gpus |
            /usr/bin/python3 -c 'import json, sys; sys.exit(json.load(sys.stdin).get("msg") != "invalid sign")'
        ;;
    restore-socket)
        if test -f "$runtime/socket.acl" && test -S "$upstream"; then
            if test -S "$socket" && test -f "$runtime/relay.inode" &&
               test "$(stat -c '%d:%i' -- "$socket")" = "$(cat "$runtime/relay.inode")"; then
                unlink "$socket"
            fi
            if test ! -e "$socket"; then
                mv -T -- "$upstream" "$socket"
            fi
        fi
        ;;
    *)
        exit 2
        ;;
esac
