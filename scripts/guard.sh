#!/bin/sh
# guard.sh <logfile> <command...>
# Run a command, aborting if macOS Swapouts grows by >4096 pages (64 MB)
# since start. Exit 0 = clean, 1 = aborted, 2 = command failed.
LOG=$1; shift
MAXP=${GUARD_MAXPAGES:-4096}
BASE=$(vm_stat | awk '/Swapouts/{gsub(/\./,"",$2); print $2}')
echo "GUARD start base_swapouts=$BASE max_pages=$MAXP $(date)" >> "$LOG"
"$@" >> "$LOG" 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  sleep 5
  CUR=$(vm_stat | awk '/Swapouts/{gsub(/\./,"",$2); print $2}')
  DELTA=$((CUR - BASE))
  if [ $DELTA -gt $MAXP ]; then
    echo "GUARD_ABORT swapouts_delta=$DELTA killing $PID $(date)" >> "$LOG"
    kill -9 $PID 2>/dev/null
    pkill -9 -P $PID 2>/dev/null
    exit 1
  fi
done
wait $PID
RC=$?
CUR=$(vm_stat | awk '/Swapouts/{gsub(/\./,"",$2); print $2}')
DELTA=$((CUR - BASE))
echo "GUARD_DONE exit=$RC swapouts_delta=$DELTA $(date)" >> "$LOG"
[ $RC -eq 0 ] && exit 0 || exit 2
