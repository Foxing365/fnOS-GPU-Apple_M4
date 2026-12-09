#!/bin/sh
set -eu
umask 077

project=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
stage=$1
base=/root/fnos-apple-accel
worker=/usr/trim/lib/ai_manager/com.trim.face_det/cp311/face_det.bin
unit=/etc/systemd/system/fnos-apple-accel.service
dropin=/etc/systemd/system/ai_manager.service.d/fnos-apple-accel.conf

. "$stage/boot.env"
test "$(hostname)" = "$LAB_HOSTNAME"
case "$FNOS_APPLE_ENDPOINT" in
    https://*) ;;
    *) echo "Production inference requires HTTPS." >&2; exit 1 ;;
esac
test "$FNOS_APPLE_CA_FILE" = "$base/ca.crt"
test -s "$stage/ca.crt"
test -s "$stage/token"
test -s "$stage/recovery-photos.json"
test ! -e "$base"
test ! -e "$unit"
test ! -e "$dropin"
if mountpoint -q "$worker"; then
    echo "The stock face worker is already mounted." >&2
    exit 1
fi
test -S /run/ai_manager_internal.sock
systemctl is-active --quiet ai_manager.service

export FNOS_APPLE_BASE="$base" FNOS_APPLE_RUNTIME=/run/fnos-apple-accel
install -d -m 700 "$base" "$base/worker" "$base/fnos_apple_accel" "$base/lab/onnxruntime"
rollback() {
    systemctl stop fnos-apple-accel.service || true
    if test -f "$base/boot-helper.sh"; then
        /bin/sh "$base/boot-helper.sh" restore-worker || true
    fi
    rm -f -- "$unit" "$dropin"
    systemctl daemon-reload
    if ! mountpoint -q "$worker" && ! mountpoint -q /usr/trim/lib/ai_manager/com.trim.img2vec/cp311/img2vec.bin; then
        rm -rf -- "$base"
    fi
}
trap rollback EXIT
install -m 600 "$stage/boot.env" "$stage/ca.crt" "$stage/token" "$stage/recovery-photos.json" "$base/"
install -m 644 "$project"/fnos_apple_accel/*.py "$base/fnos_apple_accel/"
install -m 644 "$project/lab/onnxruntime/__init__.py" "$base/lab/onnxruntime/"
install -m 700 "$project/lab/boot/wake-photos.py" "$base/wake-photos.py"
install -m 700 "$project/lab/boot/guest-boot.sh" "$base/boot-helper.sh"
install -m 700 "$worker" "$base/worker/face_det.bin"
ln -s -- "$(dirname "$worker")/lib" "$base/worker/lib"
sed 's#/root/fnos-apple-lab#/root/fnos-apple-accel#' "$project/lab/boot/face-worker.sh" > "$base/worker/bridge-launch.sh"
chmod 700 "$base/worker/bridge-launch.sh"
install -d "$(dirname "$dropin")"
install -m 644 "$project/deploy/fnos-apple-accel.service" "$unit"
install -m 644 "$project/deploy/ai-manager.conf" "$dropin"
systemctl daemon-reload
/bin/sh "$base/boot-helper.sh" prepare-worker
systemctl start fnos-apple-accel.service
test "$worker" -ef "$base/worker/bridge-launch.sh"
systemctl is-active fnos-apple-accel.service
if test -f "$stage/smart.env"; then
    /bin/sh "$project/deploy/install-smart-guest.sh" "$stage/smart.env"
fi
trap - EXIT
