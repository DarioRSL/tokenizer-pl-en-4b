#!/usr/bin/env bash
# Zajrzyj do srodka instancji E-005. Uzycie: model_ab/peek.sh <instance_id> [liczba_linii_logu=30]
# Klucz vast Fabryki (nigdy prywatny vast_ai.key) i klucz SSH poda czytane z ~/.config, nic nie jest wypisywane.
# Na zywo na podzie: ssh ... -t 'tmux attach -t e005' (Ctrl-b d wychodzi bez zabijania).
set -euo pipefail
ID="${1:?podaj instance_id}"; N="${2:-30}"
KEY="$(cat "${E005_VAST_KEY:-$HOME/.config/vast_ai_fabryka.key}")"
SSHK="${E005_SSH_KEY:-$HOME/.config/vast_pod_fabryka}"
read -r HOST PORT STATE < <(vastai show instance "$ID" --api-key "$KEY" --raw | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['ssh_host'], d['ssh_port'], d.get('actual_status'))")
echo "== instancja $ID: $STATE, $HOST:$PORT =="
ssh -i "$SSHK" -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new "root@$HOST" bash -s -- "$N" <<'REMOTE'
N="$1"; R=/workspace/e005
echo "== status.json =="; cat $R/status.json 2>/dev/null || echo "(brak status.json)"
echo; echo "== ostatnie $N linii najnowszego logu =="
L=$(ls -t $R/logs/*.log 2>/dev/null | head -1); echo "$L"; [ -n "$L" ] && tail -n "$N" "$L"
echo; echo "== nvidia-smi =="; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv
echo; echo "== tmux =="; tmux ls 2>&1 | head -3
REMOTE
