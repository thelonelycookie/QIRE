#!/bin/bash
# Phase-2-Cluster-1-Warteschlange: ein Prozess zur Zeit, 2 Threads, Wiederaufnahme (vorhandene roh/phase2_<ID>_s<seed>.json werden uebersprungen)
cd /home/user/QIRE/INSTITUT/erkundung/phase2
export OMP_NUM_THREADS=2
LOG=/tmp/claude-0/s/968225129498/scratchpad/queue.log
for job in "$@"; do
  id=${job%%:*}; seeds=${job#*:}
  for s in ${seeds//,/ }; do
    f=../roh/phase2_${id}_s${s}.json
    if [ -f "$f" ]; then echo "$(date +%T) skip $id $s" >> $LOG; continue; fi
    echo "$(date +%T) start $id $s" >> $LOG
    python3 ${id}.py --seed $s >> /tmp/claude-0/s/968225129498/scratchpad/lauf_${id}_${s}.log 2>&1
    echo "$(date +%T) ende $id $s rc=$?" >> $LOG
  done
done
echo "$(date +%T) QUEUE FERTIG $*" >> $LOG
