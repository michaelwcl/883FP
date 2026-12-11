#!/bin/sh
# to486.sh MODE DEST FILE... - copy files to DEST on the 486 (used by the build.sh scripts).
#   deploy  over the network (ssh/scp)
#   nc      over the network, unencrypted and much faster: a tar stream to the
#           486's receiver on port 9000 (/etc/init.d/S60recv). HOST, NCPORT override.
#   serial  ZMODEM over the serial console. A root shell must already be logged in on
#           the 486's serial port: log in with picocom, then quit it with Ctrl+A Ctrl+Q
#           (quits without resetting the line). picocom must not be running.
#           PORT (default /dev/ttyUSB0) and BAUD (default 9600) can be overridden.
set -e
mode=$1; dest=$2; shift 2
case $mode in
deploy)
    ssh cyberstar mkdir -p "$dest"
    scp "$@" cyberstar:"$dest"/
    ;;
nc)
    HOST=${HOST:-10.9.2.237}
    NCPORT=${NCPORT:-9000}
    d=${dest#/}
    total=0
    for f in "$@"; do total=$((total + $(stat -c %s "$f"))); done
    # flatten each name and prefix DEST; files arrive owned by root. The 486's receiver
    # restarts only after the previous transfer is written to disk, so retry while refused.
    tries=0
    while :; do
        t0=$(date +%s.%N)
        tar -cf - --owner=0 --group=0 --transform='s|.*/||' --transform="s|^|$d/|" "$@" \
            | bash -c "cat > /dev/tcp/$HOST/$NCPORT" 2>/dev/null && break
        tries=$((tries + 1))
        [ $tries -lt 30 ] || { echo "  no receiver on $HOST:$NCPORT (is S60recv running?)" >&2; exit 1; }
        [ $tries -eq 1 ] && echo "  receiver busy, retrying..."
        sleep 1
    done
    t1=$(date +%s.%N)
    awk -v n=$# -v b=$total -v s="$t0" -v e="$t1" -v d="$dest" \
        'BEGIN { t = e - s; printf "  %d files, %d bytes -> %s in %.1fs (%.0f KB/s)\n", n, b, d, t, b / 1024 / t }'
    ;;
serial)
    PORT=${PORT:-/dev/ttyUSB0}
    BAUD=${BAUD:-9600}
    SZ=$(command -v lrzsz-sz || command -v sz)
    # what is about to be sent, and roughly how long it takes (~10 bits/byte + ZMODEM overhead)
    total=0
    for f in "$@"; do
        n=$(stat -c %s "$f"); total=$((total + n))
        printf '  %-40s %9d bytes\n' "$f" "$n"
    done
    secs=$((total * 11 / BAUD))
    printf '  total %d bytes at %d baud: about %dm%02ds\n' "$total" "$BAUD" $((secs / 60)) $((secs % 60))
    # keep the port open for the whole exchange: whatever the 486 sends while it
    # is closed (rz's "ready" message) would be thrown away
    exec 3<>"$PORT"
    stty -F "$PORT" "$BAUD" raw cs8 -parenb -cstopb -echo clocal -hupcl -crtscts -ixon -ixoff
    CANCEL='\030\030\030\030\030\030\030\030\030\030\b\b\b\b\b\b\b\b\b\b'
    # cancel an rz left waiting by an earlier failed transfer (it ignores Ctrl+C),
    # clear any half-typed line, then start the receiver (-y: overwrite)
    printf "$CANCEL" >&3; sleep 1
    printf '\003\rmkdir -p %s && cd %s && rz -y\r' "$dest" "$dest" >&3
    sleep 3                                     # the 486 needs a moment to start rz
    if "$SZ" -vv "$@" <&3 >&3; then
        ok=1
    else
        ok=0
        printf "$CANCEL" >&3; sleep 1           # don't leave rz waiting on the 486
    fi
    printf '\rcd\r' >&3
    exec 3>&-
    [ $ok = 1 ] || { echo "to486.sh: serial transfer failed" >&2; exit 1; }
    ;;
*)
    echo "usage: to486.sh deploy|nc|serial DEST FILE..." >&2
    exit 2
    ;;
esac
