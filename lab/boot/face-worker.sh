#!/bin/sh
set -eu

base=/root/fnos-apple-lab
. "$base/boot.env"
test "$(hostname)" = "$LAB_HOSTNAME"

export PYTHONPATH="$base/lab:$base${PYTHONPATH:+:$PYTHONPATH}"
export FNOS_APPLE_ENDPOINT FNOS_APPLE_MODEL_KEYS
export FNOS_APPLE_TOKEN_FILE="$base/token"
export FNOS_APPLE_SELECTION_FILE="$base/selected"
exec "$base/worker/face_det.bin" "$@"
