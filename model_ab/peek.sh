#!/usr/bin/env bash
# Zajrzyj do srodka instancji E-005. Uzycie: model_ab/peek.sh <instance_id> [liczba_linii_logu=15]
# Pokazuje WSZYSTKIE karty: tabela z status.json (przebieg, krok, tok/s, ETA, util, pamiec), faza, koszt, straznik; potem
# ostatnie linie najnowszego logu i pelne nvidia-smi. Klucz vast Fabryki (nigdy prywatny vast_ai.key) i klucz SSH poda czytane z ~/.config, nic nie jest wypisywane.
# Na zywo na podzie: ssh ... -t 'tmux attach -t e005' (Ctrl-b d wychodzi bez zabijania).
set -euo pipefail
ID="${1:?podaj instance_id}"; N="${2:-15}"
KEY="$(cat "${E005_VAST_KEY:-$HOME/.config/vast_ai_fabryka.key}")"
SSHK="${E005_SSH_KEY:-$HOME/.config/vast_pod_fabryka}"
read -r HOST PORT STATE < <(vastai show instance "$ID" --api-key "$KEY" --raw | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['ssh_host'], d['ssh_port'], d.get('actual_status'))")
echo "== instancja $ID: $STATE, $HOST:$PORT =="
ssh -i "$SSHK" -p "$PORT" -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new "root@$HOST" env E005_TAG="${E005_TAG:-e005}" bash -s -- "$N" <<'REMOTE'
N="$1"; R="/workspace/${E005_TAG:-e005}"
python3 - "$R" <<'PY'
import json, sys
try:
    s = json.load(open(sys.argv[1] + "/status.json"))
except Exception as e:
    print("(brak status.json:", e, ")"); raise SystemExit
print(f"faza={s.get('phase')} ({s.get('phase_detail')}) | gotowe {s.get('done_runs')}/{s.get('planned_runs')} przebiegow | ETA calosci {s.get('eta_h')} h")
print(f"czas {s.get('elapsed_h')} h | wydano ~${s.get('usd_spent_est')} z ${s.get('usd_limit')} ($/h calej instancji {s.get('usd_per_h')}) | projekcja ${s.get('usd_projected_total')} | straznik: {s.get('guard')} {s.get('guard_actions') or ''}")
print(f"blad: {s.get('last_error') or '-'}")
print("karta | stan                  | przebieg              | krok/kroki   | tok/s    | ETA min | bpb~   | util% | pamiec MB       | temp")
for c in s.get("cards", []):
    st = f"{c['step']}/{c['steps']}" if c.get("step") is not None else "-"
    print(f"{c['gpu']:>5} | {str(c.get('state')):<21} | {str(c.get('run') or '-'):<21} | {st:<12} | {str(round(c['tok_s']) if c.get('tok_s') else '-'):<8} | {str(c.get('eta_min') or '-'):<7} | "
          f"{str(round(c['train_bpb_est'], 3) if c.get('train_bpb_est') else '-'):<6} | {str(c.get('util')):<5} | {c.get('mem_used_mb')}/{c.get('mem_total_mb')} | {c.get('temp')}")
PY
echo; echo "== ostatnie $N linii najnowszego logu =="
L=$(ls -t $R/logs/*.log 2>/dev/null | head -1); echo "$L"; [ -n "$L" ] && tail -n "$N" "$L"
echo; echo "== nvidia-smi =="; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv
echo; echo "== tmux =="; tmux ls 2>&1 | head -3
REMOTE
