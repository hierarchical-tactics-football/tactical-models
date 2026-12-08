#!/usr/bin/env bash
# Run (or resume) a search stage and keep the Mac awake while it runs.
#
#   bash nas/run.sh --stage A --rungs 15,30 --budget-hours 8
#
# Arguments go straight to `python3 -m nas.search`. Ctrl-C (or the time budget) stops it after
# the current epoch at worst; run the same command again to continue.
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v caffeinate >/dev/null; then
  exec caffeinate -dims python3 -m nas.search "$@"
else
  exec python3 -m nas.search "$@"
fi
