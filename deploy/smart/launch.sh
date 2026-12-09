#!/bin/sh
set -eu
base=${FNOS_APPLE_BASE:-/root/fnos-apple-accel}
. "$base/boot.env"
test "$(hostname)" = "$LAB_HOSTNAME"
. "$base/smart/smart.env"
export PYTHONPATH="$base/smart/overlay:$base${PYTHONPATH:+:$PYTHONPATH}"
export FNOS_APPLE_ENDPOINT="$FNOS_APPLE_SMART_ENDPOINT" FNOS_APPLE_MODEL_KEYS="$FNOS_APPLE_SMART_KEY"
export FNOS_APPLE_TOKEN_FILE="$base/token" FNOS_APPLE_SELECTION_FILE="$base/selected"
export FNOS_APPLE_CA_FILE FNOS_APPLE_SMART_WORKER=1
unset FNOS_APPLE_RECOVERY_DIRECTORY
exec "$base/smart/img2vec.bin" "$@"
