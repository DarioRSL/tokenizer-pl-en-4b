#!/usr/bin/env bash
# Straznik E-005 na Macu. Uzycie: model_ab/watch.sh <instance_id> <usd_limit> <usd_per_h>
# Co 15 min SSH + vastai; log: artifacts/e005-run/watch.log; konczy sie kodem != 0 (opis w model_ab/watch.py), nic nie niszczy.
set -euo pipefail
[ $# -eq 3 ] || { echo "uzycie: $0 <instance_id> <usd_limit> <usd_per_h>"; exit 64; }
cd "$(dirname "$0")/.."
exec caffeinate -i python3 -m model_ab.watch "$@"
