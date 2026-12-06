#!/bin/sh
set -eu

: "${FNOS_ORT_PATH:?Set to the original worker Python site-packages directory.}"
: "${FNOS_FACE_WORKER:?Set to the original face_det.bin path.}"
: "${FNOS_FACE_MODELS:?Set to the directory containing det.onnx and rec.onnx.}"
: "${FNOS_APPLE_ENDPOINT:?Set to the Mac inference endpoint.}"
: "${FNOS_APPLE_TOKEN_FILE:?Set to the inference token file.}"

if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
    echo "Usage: sh lab/run-face-worker.sh /path/to/test-image.jpg" >&2
    exit 2
fi

repository="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
image="$(realpath -- "$1")"
workdir="$(mktemp -d /tmp/fnos-apple-worker.XXXXXX)"
worker=
cleanup() {
    if [ -n "$worker" ]; then
        kill "$worker" 2>/dev/null || :
        wait "$worker" 2>/dev/null || :
    fi
    rm -rf -- "$workdir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

det="$FNOS_FACE_MODELS/det.onnx"
rec="$FNOS_FACE_MODELS/rec.onnx"
det_key="$(sha256sum -- "$det" | cut -d ' ' -f 1)"
rec_key="$(sha256sum -- "$rec" | cut -d ' ' -f 1)"
export FNOS_APPLE_MODEL_KEYS="$det_key,$rec_key"
export PYTHONPATH="$repository/lab:$repository:$FNOS_ORT_PATH"
export LD_LIBRARY_PATH="/usr/trim/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

socket="$workdir/face.sock"
timeout --kill-after=3s 65s "$FNOS_FACE_WORKER" \
    --socket_path "$socket" --log_file "$workdir/worker.log" \
    --model_format ONNX --device CPU --num_threads_onnx 1 \
    --resolution 640 --confidence "${FNOS_FACE_CONFIDENCE:-0.7}" \
    --det_model "$det" --rec_model "$rec" >"$workdir/worker-stdio.log" 2>&1 &
worker=$!
for attempt in $(seq 1 50); do
    if [ -S "$socket" ] || ! kill -0 "$worker" 2>/dev/null; then
        break
    fi
    sleep 1
done
if [ ! -S "$socket" ]; then
    tail -25 "$workdir/worker-stdio.log" >&2
    exit 1
fi

python3 -c 'import json, sys; print(json.dumps({
    "method": "inferFaceDet", "body": {"image": sys.argv[1]}
}))' "$image" >"$workdir/request.json"
curl --silent --show-error --fail --max-time 12 --unix-socket "$socket" \
    -H 'Content-Type: application/json' --data-binary "@$workdir/request.json" \
    http://localhost/task >"$workdir/response.json"
python3 -c 'import json, sys
with open(sys.argv[1]) as response_file:
    response = json.load(response_file)
code = response["code"]
print(json.dumps({"code": code, "faces": len(response.get("data", {}).get("embeddingList", []))}))
raise SystemExit(bool(code))' "$workdir/response.json"
