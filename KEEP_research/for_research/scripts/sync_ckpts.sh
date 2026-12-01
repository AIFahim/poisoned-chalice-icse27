#!/bin/bash
# Pull every Sonic checkpoint/adapter/activation to local disk.
# /scratch is NOT backed up and is purged, so this runs on a timer rather than once at the end:
# a checkpoint that only exists on /scratch is one power-cycle from gone.
# Safe to run repeatedly and concurrently with training -- rsync is incremental, and a checkpoint
# still being written is simply re-synced on the next pass.
set -u
R=sonic:/scratch/25275311
L=/home/aifahim/dev/personal/poisoned_chalice_icse27/models
LOG=$L/.sync.log
mkdir -p "$L"
exec 9>"$L/.sync.lock"
# openconnect brings the tunnel up without installing UCD's DNS, so login.ucd.ie may not
# resolve even while the VPN is connected. Resolve it ourselves via public DNS and connect by
# IP, keeping HostKeyAlias so the host key is still verified against the stored one.
IP=$(getent hosts login.ucd.ie 2>/dev/null | awk '{print $1; exit}')
[ -z "$IP" ] && IP=$(nslookup login.ucd.ie 1.1.1.1 2>/dev/null | awk '/^Address: /{a=$2} END{print a}')
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30"
[ -n "$IP" ] && SSH="$SSH -o HostName=$IP -o HostKeyAlias=login.ucd.ie"

flock -n 9 || { echo "$(date -Is) already running, skip" >>"$LOG"; exit 0; }
echo "=== $(date -Is) sync start ===" >>"$LOG"
# qwft_out/qwft_adapter are deliberately absent: both already exist locally as models/qwft/
# (7 checkpoints + adapter, 45G). Listing them here re-downloads 43G on every pass.
for d in full4b_out full4b_model qw38_out qw38_adapter q38_out q38_adapter \
         ft_adapter ft2_adapter ft3_adapter ft_out ft2_out ft3_out \
         qwl1024_out qwl2048_out qwl1024_adapter qwl2048_adapter; do
  rsync -a --partial --timeout=120 \
        -e "$SSH" \
        "$R/$d" "$L/" >>"$LOG" 2>&1 && echo "  ok $d" >>"$LOG"
done
# Activations: expensive to regenerate (hours of GPU). These land in $L ROOT, not a subdir --
# ~27 of them are already there, and syncing to a subdir makes rsync blind to that and
# re-download tens of GB every pass. Same destination => rsync skips what already matches.
rsync -a --partial --timeout=120 \
      -e "$SSH" \
      --include="*act*.npy" --include="*act*_meta.csv" \
      --include="qwctx_*.npy" --include="qwctx_*_meta.csv" --exclude="*" \
      "$R/" "$L/" >>"$LOG" 2>&1 && echo "  ok activations" >>"$LOG"
# Stage-2 work: the shippable package (trimmed helpers + adapters, ~121G), every s2r adapter/score/
# activation/rehearsal output, and the Sonic-side job scripts + logs (mia/s2r) and code (mia/src).
for d in s2pkg s2r s3ref s4; do
  rsync -a --partial --timeout=120 -e "$SSH" "$R/$d" "$L/" >>"$LOG" 2>&1 && echo "  ok $d" >>"$LOG"
done
rsync -a --partial --timeout=120 -e "$SSH" sonic:/home/people/25275311/mia/s2r/ "$L/sonic_mia_s2r/" >>"$LOG" 2>&1 && echo "  ok sonic_mia_s2r" >>"$LOG"
rsync -a --partial --timeout=120 -e "$SSH" sonic:/home/people/25275311/mia/src/ "$L/sonic_mia_src/" >>"$LOG" 2>&1 && echo "  ok sonic_mia_src" >>"$LOG"
# submission CSVs produced by training jobs
rsync -a --partial --timeout=120 \
      -e "$SSH" \
      --include="sub_*.csv" --exclude="*" \
      sonic:/home/people/25275311/mia/ "$L/submissions/" >>"$LOG" 2>&1 && echo "  ok submissions" >>"$LOG"
echo "=== $(date -Is) sync done, local total: $(du -sh $L 2>/dev/null | cut -f1) ===" >>"$LOG"
