#!/bin/sh
set -eu

base=${FNOS_APPLE_BASE:-/root/fnos-apple-lab}
runtime=${FNOS_APPLE_RUNTIME:-/run/fnos-apple-lab}
socket=/run/ai_manager_internal.sock
upstream=$runtime/stock.sock
staged=$runtime/relay.sock
worker=/usr/trim/lib/ai_manager/com.trim.face_det/cp311/face_det.bin
launcher=$base/worker/bridge-launch.sh

. "$base/boot.env"
test "$(hostname)" = "$LAB_HOSTNAME"

verify_socket() {
    curl --silent --fail --max-time 1 --unix-socket "$1" http://localhost/v1/setting/gpus |
        /usr/bin/python3 -c 'import json, sys; payload = sys.stdin.read(); data = json.loads(payload) if payload else {}; sys.exit(data.get("code") != 5000 or data.get("msg") != "invalid sign")'
}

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
            if test -S "$socket" && verify_socket "$socket"; then
                break
            fi
            sleep 0.5
        done
        test -S "$socket"
        verify_socket "$socket"
        test ! -e "$upstream"
        getfacl -c -- "$socket" >"$runtime/socket.acl"
        ln -T -- "$socket" "$upstream"
        ;;
    relay)
        detector=${FNOS_APPLE_MODEL_KEYS%%,*}
        recognizer=${FNOS_APPLE_MODEL_KEYS#*,}
        set --
        if [ -n "${FNOS_APPLE_RESUME_COMMAND:-}" ]; then
            install -d -m 700 "$base/recovery"
            set -- --recovery-directory "$base/recovery" --resume-command "$FNOS_APPLE_RESUME_COMMAND"
        fi
        if [ -n "${FNOS_APPLE_CA_FILE:-}" ]; then
            set -- "$@" --ca-file "$FNOS_APPLE_CA_FILE"
        fi
        exec /usr/bin/python3 -m fnos_apple_accel.manager \
            --listen "$staged" --upstream "$upstream" \
            --endpoint "$FNOS_APPLE_ENDPOINT" --token-file "$base/token" \
            --model-key "$detector" --model-key "$recognizer" \
            --selection-file "$base/selected" \
            --verified-unsupported-code "$FNOS_APPLE_REJECTION_CODE" \
            --verified-unsupported-message "$FNOS_APPLE_REJECTION_MESSAGE" "$@"
        ;;
    ready)
        for attempt in $(seq 1 24); do
            test ! -S "$staged" || break
            sleep 0.5
        done
        test -S "$staged"
        setfacl --set-file="$runtime/socket.acl" "$staged"
        verify_socket "$staged"
        stat -c '%d:%i' -- "$staged" >"$runtime/relay.inode"
        test "$socket" -ef "$upstream"
        mv -Tf -- "$staged" "$socket"
        ;;
    restore-socket)
        if test -S "$upstream" && test -f "$runtime/relay.inode"; then
            if test -S "$socket" &&
               test "$(stat -c '%d:%i' -- "$socket")" = "$(cat "$runtime/relay.inode")"; then
                mv -Tf -- "$upstream" "$socket"
            elif test ! -e "$socket"; then
                mv -Tn -- "$upstream" "$socket"
            fi
        fi
        ;;
    *)
        exit 2
        ;;
esac
