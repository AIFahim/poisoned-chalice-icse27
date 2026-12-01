#!/bin/bash
# waits for the zip build, then uploads to md.fahim@ucdconnect.ie (rclone remote gdrive:) and verifies checksums
cd /home/aifahim/dev/personal/poisoned_chalice_icse27/KEEP_research
R=~/.local/bin/rclone; DEST="gdrive:AlienX Stage-2 package (2026-11-30)"
until grep -qE "ALL_DONE|ZIP_FAILED" zip_build.log; do sleep 30; done
grep -q ALL_DONE zip_build.log || { echo "$(date) zip failed, nothing uploaded"; exit 1; }
echo "$(date) zip OK: $(cat alienx_final_package.zip.sha256)"
S=$(date +%s)
$R copy alienx_final_package.zip "$DEST" --drive-chunk-size 256M --transfers 1 --retries 10 --low-level-retries 50 \
   --stats 2m --stats-one-line -v 2>&1 | grep -v "shared Google Drive client_id"
rc=${PIPESTATUS[0]}; echo "$(date) upload exit=$rc after $(( ($(date +%s)-S)/60 )) min"
$R copy alienx_final_package.zip.sha256 "$DEST" 2>/dev/null
$R copy final_package/README.md "$DEST" 2>/dev/null
$R copy final_package/MODEL_LICENSES.md "$DEST" 2>/dev/null
echo "$(date) verifying: Drive's MD5 vs the local file"
$R check alienx_final_package.zip "$DEST" --one-way 2>&1 | grep -vE "client_id|NOTICE" | tail -3
echo "$(date) UPLOAD_FINISHED exit=$rc"
