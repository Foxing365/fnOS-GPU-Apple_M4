#!/bin/sh
# Run in an idle maintenance window to add the image encoder to a face bridge.
set -eu
umask 077
test "$#" -eq 1 || { echo "Usage: $0 <smart.env>" >&2; exit 2; }
config=$(CDPATH='' cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")
project=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
base=/root/fnos-apple-accel
worker=/usr/trim/lib/ai_manager/com.trim.img2vec/cp311/img2vec.bin
drop=/etc/systemd/system/ai_manager.service.d/fnos-smart-img2vec.conf
smart=$base/smart
relay=$base/fnos_apple_accel/manager.py
. "$base/boot.env"
test "$(hostname)" = "$LAB_HOSTNAME"
. "$config"
case "$FNOS_APPLE_SMART_ENDPOINT" in https://*) ;; *) echo "Smart inference requires HTTPS." >&2; exit 1;; esac
case "$FNOS_APPLE_SMART_KEY" in *[!0123456789abcdef]*) exit 1;; esac
test "${#FNOS_APPLE_SMART_KEY}" -eq 64
test -s "$FNOS_APPLE_CA_FILE"
test -s "$base/token"
test -s "$relay"
exec 9<"$base"
flock -x 9
if test -e "$smart" || test -e "$drop"; then
    # A standalone rollback keeps its original executable and configuration.
    if ! cmp -s "$config" "$smart/smart.env" ||
        ! cmp -s "$project/deploy/smart/smart.conf" "$smart/smart.conf" ||
        ! test -x "$smart/launch.sh" || ! test -x "$smart/mount-smart.sh"; then
        echo "Existing Smart Photos files differ. Review them before replacing them." >&2
        exit 1
    fi
    if test -e "$drop"; then
        cmp -s "$smart/smart.conf" "$drop" || { echo "Existing Smart Photos drop-in differs." >&2; exit 1; }
        "$smart/mount-smart.sh" start
    else
        systemctl is-active --quiet fnos-apple-accel.service
        was_mounted=0
        mountpoint -q "$worker" && was_mounted=1
        "$smart/mount-smart.sh" start
        # If persistence fails, undo only a mount added by this invocation.
        install -m 644 "$smart/smart.conf" "$drop" && systemctl daemon-reload || {
            rm -f -- "$drop"
            test "$was_mounted" = 1 || "$smart/mount-smart.sh" stop
            systemctl daemon-reload
            exit 1
        }
    fi
    test "$worker" -ef "$smart/launch.sh"
    echo "Smart Photos is configured."
    exit 0
fi
test -f "$worker"
if mountpoint -q "$worker"; then
    echo "The image worker already has a mount." >&2
    exit 1
fi
systemctl is-active --quiet fnos-apple-accel.service
# The initial public face release applied its 8-second connect timeout to inference.
# Only replace that exact release. Preserve locally customized relays.
replace_relay=0
old_relay=b4b56fcfa55baa4b74692882fb174521f61fc67765da56a259a2343140336b25
if test "$(sha256sum "$relay" | cut -d' ' -f1)" = "$old_relay"; then
    replace_relay=1
elif ! grep -q 'self.sock.settimeout(AI_RESPONSE_TIMEOUT)' "$relay"; then
    echo "Custom face relay: check the inference read timeout before adding Smart Photos." >&2
    exit 1
fi
staging=$(mktemp -d "$base/.smart-install.XXXXXXXX")
installed=0
relay_changed=0
rollback() {
    status=$?
    trap - EXIT
    if test "$status" -ne 0 && test "$installed" = 1; then
        if ! "$smart/rollback.sh"; then
            echo "Kept $smart for recovery after an incomplete rollback." >&2
            exit "$status"
        fi
        if test "$relay_changed" = 1; then
            cp -p -- "$smart/manager.before-smart.py" "$relay.restore"
            mv -fT -- "$relay.restore" "$relay"
            systemctl restart fnos-apple-accel.service || {
                echo "Restored the previous relay file; check fnos-apple-accel.service." >&2
                exit "$status"
            }
        fi
        rm -rf -- "$smart"
    fi
    rm -rf -- "$staging"
    exit "$status"
}
trap rollback EXIT
install -d -m 700 "$staging/overlay/onnxruntime"
install -m 700 "$worker" "$staging/img2vec.bin"
ln -s -- "$(dirname -- "$worker")/lib" "$staging/lib"
install -m 600 "$config" "$staging/smart.env"
install -m 600 "$project/lab/onnxruntime/__init__.py" "$staging/overlay/onnxruntime/__init__.py"
install -m 600 "$project/deploy/smart/smart_bridge.py" "$staging/overlay/"
install -m 700 "$project/deploy/smart/"*.sh "$staging/"
install -m 644 "$project/deploy/smart/smart.conf" "$staging/"
if test "$replace_relay" = 1; then
    cp -p -- "$relay" "$staging/manager.before-smart.py"
fi
mv -T -- "$staging" "$smart"
installed=1
if test "$replace_relay" = 1; then
    install -m 644 "$project/fnos_apple_accel/manager.py" "$smart/manager.next"
    mv -fT -- "$smart/manager.next" "$relay"
    relay_changed=1
    systemctl restart fnos-apple-accel.service
fi
install -m 644 "$smart/smart.conf" "$drop"
systemctl daemon-reload
"$smart/mount-smart.sh" start
test "$worker" -ef "$smart/launch.sh"
systemctl is-active --quiet fnos-apple-accel.service
echo "Smart Photos is configured for the next image worker start."
