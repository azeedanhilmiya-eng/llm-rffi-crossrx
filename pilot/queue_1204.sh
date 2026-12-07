#!/bin/bash
# 2026-12-04 23:0x (user: "你把要跑的验证以及模型都一次性排上，我九个小时后再看"; "你尽量把九小时跑满，把我们需要的验证都跑上").
# Overnight queue (pre-registered in 千问实验记录.md, "过夜队列"): runs the stage scripts pilot/q1204_NN_*.sh one at a time,
# lowest NN first. A stage runs only when pilot/q1204_NN_*.ok exists and holds the stage script's md5 (written on the Mac
# after the script, so a half-uploaded script never runs). A failed stage is logged and the queue goes on. When no stage is
# ready the queue looks again every 2 min; it exits at 08:30 on 12-05. Stage logs: logs/q1204_NN_*.log; done markers:
# logs/q1204_done/. Nothing is deleted or overwritten here.
# Started by the waiter launched 22:53:55 (logs/queue_1204.log) once pilot/queue_1204.ready exists.
R=/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx
cd "$R" || exit 1
D=logs/q1204_done
mkdir -p $D
echo "== $(date) queue 1204 start"
md5sum pilot/queue_1204.sh
END=$(date -d "2026-12-05 08:30" +%s)
while [ "$(date +%s)" -lt "$END" ]; do
  next=""
  for s in $(ls pilot/q1204_*.sh 2>/dev/null | sort); do
    b=$(basename "$s" .sh)
    [ -e "$D/$b" ] && continue
    [ -f "pilot/$b.ok" ] || continue
    want=$(tr -dc 0-9a-f < "pilot/$b.ok" | cut -c1-32)
    have=$(md5sum "$s" | cut -c1-32)
    if [ "$want" != "$have" ]; then
      [ -e "$D/$b.mismatch" ] || { echo "== $(date) $b: md5 $have, marker $want: not run (looked at again later)"; touch "$D/$b.mismatch"; }
      continue
    fi
    next=$s
    break
  done
  if [ -z "$next" ]; then sleep 120; continue; fi
  b=$(basename "$next" .sh)
  echo "== $(date) stage $b start (md5 $(md5sum "$next" | cut -c1-8))"
  bash "$next" >> "logs/$b.log" 2>&1
  rc=$?
  echo "$rc $(date)" > "$D/$b"
  echo "== $(date) stage $b end (exit $rc)"
done
echo "== $(date) queue 1204 end (08:30 reached)"
