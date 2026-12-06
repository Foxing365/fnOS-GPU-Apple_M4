#!/bin/sh
set -eu

base=${FNOS_APPLE_BASE:-/root/fnos-apple-lab}
. "$base/boot.env"
test "$(hostname)" = "$LAB_HOSTNAME"

export PYTHONPATH="$base/lab:$base${PYTHONPATH:+:$PYTHONPATH}"
export FNOS_APPLE_ENDPOINT FNOS_APPLE_MODEL_KEYS
export FNOS_APPLE_TOKEN_FILE="$base/token"
export FNOS_APPLE_SELECTION_FILE="$base/selected"
if [ -n "${FNOS_APPLE_CA_FILE:-}" ]; then
    export FNOS_APPLE_CA_FILE
fi
if [ -n "${FNOS_APPLE_RESUME_COMMAND:-}" ]; then
    export FNOS_APPLE_RECOVERY_DIRECTORY="$base/recovery"
fi
exec "$base/worker/face_det.bin" "$@"
