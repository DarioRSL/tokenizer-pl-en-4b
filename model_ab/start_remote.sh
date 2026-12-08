#!/usr/bin/env bash
# Start E-005 na ISTNIEJACEJ instancji Vast (konta Fabryki): wysyla paczke, weryfikuje sha256, startuje tmux `e005`.
# NIE tworzy instancji (komenda `vastai create instance` jest w docs/e005-plan-modele.md sekcja 12, robi ja koordynator).
# Uzycie: model_ab/start_remote.sh <instance_id> <usd_per_h> <faza: calib|all> [usd_limit=30]
#   1) calib  - 5-10 min na JEDNEJ karcie: CUDA/bf16/compile/micro-bs/tok/s (opcjonalnie osobno)
#   2) all    - REKOMENDOWANE: calib na karcie 0 rownolegle z danymi (CPU) -> brama kosztu -> pilot LR (od 3 kart) -> kolejka przebiegow (jeden na karte) -> analiza
#      (pomija calib, jesli CALIB_DONE juz jest). Wymiana pliku tokenizera po wgraniu paczki: E005_REUPLOAD=1 przed wywolaniem (nadpisuje /workspace/$TAG-bundle).
# E-007 (inne ramiona): E005_TAG=e007 (katalog paczki artifacts/e007-launch, sesja tmux e007, /workspace/e007*), E005_TOKENIZERS="v0.1-64k L_nl ...", E005_REF_TOKENIZERS (tylko tokenizacja),
#   E005_EQSTEPS="X:P" (kontrola rownych krokow), E005_PILOT=0 (LR 1e-3 jak w E-005), E005_SEEDS, E005_CONTRASTS "a:b c:d" - wszystko przechodzi na pod.
# E-008 (skala): dodatkowo E005_MODEL=125m (preset rozmiaru, patrz budget.PRESETS), E005_SPEC=<sciezka NA PODZIE do data_spec_e008.json>, E005_BUDGET_GB=4.4 (tylko prognozy calib; rozmiar korpusu = budget_bytes w specyfikacji),
#   E005_LR (nadpisanie LR presetu), E005_BUDGET_BYTES (nadpisanie budzetu korpusu), E005_OVERHEAD_H (start przed trenowaniem w h, domyslnie 0,75; dla E-008 ok. 1,0).
# Wymaga: artifacts/${E005_TAG:-e005}-launch/ (model_ab/pack_launch.sh), ~/.config/vast_ai_fabryka.key, ~/.config/vast_pod_fabryka.
set -euo pipefail
cd "$(dirname "$0")/.."
ID="${1:?instance_id}"; USDH="${2:?usd_per_h}"; PHASE="${3:?calib|all}"; LIMIT="${4:-30}"
KEY="$(cat "${E005_VAST_KEY:-$HOME/.config/vast_ai_fabryka.key}")"; SSHK="${E005_SSH_KEY:-$HOME/.config/vast_pod_fabryka}"
read -r HOST PORT START < <(vastai show instance "$ID" --api-key "$KEY" --raw | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['ssh_host'], d['ssh_port'], int(d['start_date']))")
SSH=(ssh -i "$SSHK" -p "$PORT" -o BatchMode=yes -o StrictHostKeyChecking=accept-new "root@$HOST")
TAG="${E005_TAG:-e005}"; L="artifacts/$TAG-launch"
if [ "${E005_REUPLOAD:-0}" = "1" ] || ! "${SSH[@]}" test -f /workspace/$TAG-bundle/model_ab/run_all.sh; then
  "${SSH[@]}" "mkdir -p /workspace/$TAG-bundle /workspace/$TAG"
  scp -i "$SSHK" -P "$PORT" -o StrictHostKeyChecking=accept-new "$L/bundle.tgz" "root@$HOST:/workspace/$TAG-bundle/bundle.tgz"
  LOCAL=$(shasum -a 256 "$L/bundle.tgz" | cut -d' ' -f1)
  REMOTE=$("${SSH[@]}" "sha256sum /workspace/$TAG-bundle/bundle.tgz" | cut -d' ' -f1)
  [ "$LOCAL" = "$REMOTE" ] || { echo "sha256 paczki sie nie zgadza ($LOCAL vs $REMOTE)"; exit 1; }
  "${SSH[@]}" "cd /workspace/$TAG-bundle && tar xzf bundle.tgz && ls tokenizers manifests"
  echo "paczka wgrana, sha256 OK: $LOCAL"
fi
# zmienne eksperymentu przechodza na pod tylko gdy ustawione (puste = domyslne run_all.sh); wartosci w cudzyslowach, bez znakow ' i "
PASS=""; for v in E005_TOKENIZERS E005_REF_TOKENIZERS E005_EQSTEPS E005_PILOT E005_SEEDS E005_CONTRASTS E005_MODEL E005_LR E005_SPEC E005_BUDGET_BYTES E005_TOKENS_PER_RUN E005_OVERHEAD_H; do [ -n "${!v:-}" ] && PASS="$PASS $v=\"${!v}\""; done
EXTRA=""; [ -f "$L/tokenizers/ours-def128.json" ] && EXTRA="ours-def128"
"${SSH[@]}" "tmux kill-session -t $TAG 2>/dev/null; rm -f /workspace/$TAG/STOP; tmux new-session -d -s $TAG -c /workspace/$TAG-bundle \
  'E005_BUNDLE=/workspace/$TAG-bundle E005_ROOT=/workspace/$TAG E005_PHASE=$PHASE E005_USD_PER_H=$USDH E005_USD_LIMIT=$LIMIT E005_START_EPOCH=$START E005_BUDGET_GB=${E005_BUDGET_GB:-1.4} E005_SELF_DESTRUCT=0$PASS E005_EXTRA_TOKENIZERS=\"$EXTRA\" bash model_ab/run_all.sh 2>&1 | tee -a /workspace/$TAG/logs-tmux.log; echo KONIEC-RUN_ALL; sleep 36000'"
echo "start: faza=$PHASE, \$/h=$USDH, limit=$LIMIT, 128k='$EXTRA'. Podglad: model_ab/peek.sh $ID ; straznik: model_ab/watch.sh $ID $LIMIT $USDH"
