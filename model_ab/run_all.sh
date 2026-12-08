#!/usr/bin/env bash
# E-005 na podzie GPU: kalibracja (karta 0) || dane+tokenizacja (CPU) -> pilot LR -> kolejka przebiegow, JEDEN PRZEBIEG NA KARTE (N z nvidia-smi) -> analiza -> paczka.
#
# NIE zawiera zadnego klucza. Samozniszczenie instancji uzywa wylacznie kluczy wstrzykiwanych przez Vast do
# kontenera ($CONTAINER_ID, $CONTAINER_API_KEY - klucz instancyjny; docs.vast.ai/guides/instances/docker-environment).
# Wejscie (paczka wgrana na pod, np. `tar czf bundle.tgz model_ab tokenizers manifests` + scp):
#   $BUNDLE/model_ab/            kod (ten katalog)
#   $BUNDLE/tokenizers/<nazwa>.json   tokenizery (nazwy w TOKENIZERS)
#   $BUNDLE/manifests/*.json     manifesty danych tokenizerow (nasz, Ani, v8 + wykluczenia) do kontroli rozlacznosci
# Zmienne (domyslne w nawiasach):
#   E005_ROOT (/workspace/e005)   E005_BUNDLE (katalog nad model_ab)   E005_SEEDS ("1 2 3")
#   E005_TOKENIZERS ("ours-def64 ania-tok64k slayer-v8 ours-nosuper64")   E005_EXTRA_TOKENIZERS ("" lub "ours-def128")
#   E005_SPEC (model_ab/data_spec.json)   E005_MAX_SHARDS (0 = caly budzet; >0 tylko do prob)
#   E005_DEST (user@host:/sciezka - push scp/rsync z weryfikacja sha256)  E005_SELF_DESTRUCT (0|1)
#   E005_ACK_TIMEOUT_MIN (120)    E005_PHASE (calib|all|data|pilot|train|pack)    E005_PEAK_TFLOPS (szczyt bf16 GPU do MFU w calib)
#   E005_USD_PER_H (znany $/h CALEJ instancji, WYMAGANE do straznika)  E005_USD_LIMIT (30)  E005_BUDGET_GB (1.5)
#   E005_PILOT (auto = pilot, gdy kart >= 3; 1 = zawsze; 0 = LR 1e-3 bez pilota)
#   E005_EQSTEPS ("X:P Y:Q": KONTROLA ROWNYCH KROKOW; ramie X trenowane tyle krokow, ile ma partner P, jako przebieg `X-eqsteps` na tokenizacji X;
#      X i P musza byc w E005_TOKENIZERS albo E005_REF_TOKENIZERS, X ma miec WIECEJ krokow niz P; kolejka: najpierw rowne bajty, kontrole na koncu)
#   E005_REF_TOKENIZERS (ramiona tylko TOKENIZOWANE, nie trenowane w rownych bajtach: ich przebiegi bierzemy z wczesniejszego eksperymentu; potrzebne jako X/P w EQSTEPS)
#   E005_CONTRASTS ("a:b c:d": kontrasty glowne dla analyze.py; domyslnie zestaw E-005)
#   E005_MODEL ("30m" = domyslny model E-005/E-007 bez zmian | "125m" = GPT-2-small-like 768/12/12/2048, E-008; presety w model_ab/budget.py; nieznany = blad przed platna praca)
#   E005_LR (nadpisanie LR presetu: 30m 1e-3, 125m 6e-4)   E005_BUDGET_BYTES (nadpisuje budget_bytes ze specyfikacji korpusu, np. po NIEDOBORZE puli)
#   E005_START_EPOCH (opcjonalnie: czas startu instancji z vastai, domyslnie pierwsze uruchomienie tego skryptu)
# Obserwowalnosc: $ROOT/status.json (co minute, model_ab/status.py), $ROOT/phase.json, logi w $ROOT/logs/*.log.
# Straznik kosztu (status.py): plik $ROOT/SKIP_EXTRA (bez 128k) i $ROOT/STOP (train.py zapisuje ckpt i konczy; nowe przebiegi nie startuja).
# Kolejnosc: calib (karta 0) rownolegle z data (CPU) -> brama kosztu -> pilot LR -> kolejka seed-major (ziarno 1: 4 tokenizery, ziarno 2, ziarno 3), potem 128k x 3 (opcjonalne).
# Kazda karta pobiera nastepne wolne zadanie z kolejki (mkdir = atomowa blokada), wiec N kart = N przebiegow naraz, bez sztywnego podzialu.
# Wznawialne: znaczniki DONE per przebieg, zablokowane przebiegi (locks/) zdejmij recznie po awarii: rm -r $E005_ROOT/locks.
set -Eeuo pipefail

BUNDLE="${E005_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
ROOT="${E005_ROOT:-/workspace/e005}"
SEEDS="${E005_SEEDS:-1 2 3}"
TOKENIZERS="${E005_TOKENIZERS:-ours-def64 ania-tok64k slayer-v8 ours-nosuper64}"
EXTRA="${E005_EXTRA_TOKENIZERS:-}"
REF="${E005_REF_TOKENIZERS:-}"
SPEC="${E005_SPEC:-$BUNDLE/model_ab/data_spec.json}"
MAXSH="${E005_MAX_SHARDS:-0}"
PHASE="${E005_PHASE:-all}"
cd "$BUNDLE"
mkdir -p "$ROOT"/{corpus,tok,runs,locks,logs,results}
LOG="$ROOT/logs/run_all.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
setphase() { printf '{"phase": "%s", "detail": "%s", "ts": %s}\n' "$1" "${2:-}" "$(date +%s)" > "$ROOT/phase.json.tmp" && mv "$ROOT/phase.json.tmp" "$ROOT/phase.json"; }
trap 'rc=$?; [ "$rc" -ne 0 ] && ! grep -q "\"stopped\"" "$ROOT/phase.json" 2>/dev/null && setphase failed "exit $rc"; true' EXIT
[ -f "$ROOT/START_TS" ] || echo "${E005_START_EPOCH:-$(date +%s)}" > "$ROOT/START_TS"
BUDGET_GB="${E005_BUDGET_GB:-1.5}"
MODEL="${E005_MODEL:-30m}"   # preset rozmiaru modelu: flagi rozmiaru dla train.py i bench_speed (puste dla 30m = zachowanie E-005/E-007), blad = koniec przed platna praca
MODEL_ARGS="$(python3 -m model_ab.budget args "$MODEL")" || { say "zly E005_MODEL='$MODEL'"; exit 1; }
LR_DEFAULT="${E005_LR:-$(python3 -m model_ab.budget lr "$MODEL")}"
export E005_STOP_FILE="$ROOT/STOP"
export E005_TOKENS_PER_RUN="${E005_TOKENS_PER_RUN:-$(python3 -c "print(int(${BUDGET_GB}e9 / 4.37))")}"   # budzet / 4,37 B/tok (Ania, najwiecej tokenow; 1,5 GB = 343 M); po tokenizacji status.py bierze prawdziwe meta.json
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
[ "$NGPU" -ge 1 ] || { say "brak GPU (nvidia-smi)"; exit 1; }
GPU_MEM_MB=$(nvidia-smi --id=0 --query-gpu=memory.total --format=csv,noheader,nounits | tr -d " ")  # --id=0 zamiast | head -1: head zamyka potok, przy pipefail SIGPIPE (exit 141)
PILOT="${E005_PILOT:-auto}"; [ "$PILOT" = "auto" ] && { [ "$NGPU" -ge 3 ] && [ "$MODEL" = "30m" ] && PILOT=1 || PILOT=0; }   # pilot = 6 zadan po 1/4 przebiegu: tani od 3 kart; siatka LR pilota jest dla 30m, inne presety maja LR z presetu
[ "$PILOT" = "1" ] && [ "$MODEL" != "30m" ] && { say "pilot LR ma siatke dla 30m, a E005_MODEL=$MODEL: ustaw E005_PILOT=0 (LR z presetu albo E005_LR)"; exit 1; }
if [ "$PILOT" = "1" ] && [ ! -f "$ROOT/lr.txt" ] && [[ " $TOKENIZERS $REF " != *" ours-def64 "* || " $TOKENIZERS $REF " != *" ania-tok64k "* ]]; then
  say "pilot LR jest zaszyty na ramionach ours-def64 i ania-tok64k, ktorych nie ma w tej liscie: ustaw E005_PILOT=0 (LR 1e-3 jak w E-005) albo wpisz LR do \$ROOT/lr.txt. Przerywam przed platna praca."; exit 1
fi
export E005_PILOT="$PILOT" E005_NGPU="$NGPU" E005_TOKENIZERS="$TOKENIZERS" E005_EXTRA_TOKENIZERS="$EXTRA" E005_SEEDS="$SEEDS"
stopped() { [ -f "$ROOT/STOP" ]; }
# demon statusu i straznika kosztu (jedna instancja na pod)
if [ -n "${E005_USD_PER_H:-}" ] && ! { [ -f "$ROOT/status.pid" ] && kill -0 "$(cat "$ROOT/status.pid")" 2>/dev/null; }; then
  nohup python -m model_ab.status --root "$ROOT" --usd-per-h "$E005_USD_PER_H" --usd-limit "${E005_USD_LIMIT:-30}" >>"$ROOT/logs/status.log" 2>&1 &
  echo $! > "$ROOT/status.pid"; disown $!   # demon nie moze byc dzieckiem, na ktorego czeka goly `wait` (inaczej fazy data/pilot/train wisialyby w nieskonczonosc)
elif [ -z "${E005_USD_PER_H:-}" ]; then
  say "BRAK E005_USD_PER_H: straznik kosztu i status.json wylaczone. Przerywam (platna praca bez straznika jest zabroniona)."; exit 1
fi

for pair in ${E005_EQSTEPS:-}; do   # walidacja par X:P przed jakakolwiek platna praca
  x="${pair%%:*}"; p="${pair#*:}"
  ALLT=" $TOKENIZERS $REF "
  [[ "$pair" == *:* && -n "$x" && -n "$p" && "$x" != "$p" && "$ALLT" == *" $x "* && "$ALLT" == *" $p "* ]] \
    || { say "zla para E005_EQSTEPS '$pair' (X:P, oba w E005_TOKENIZERS lub E005_REF_TOKENIZERS)"; exit 1; }
done
export E005_EQSTEPS="${E005_EQSTEPS:-}"
say "GPU: $NGPU x ${GPU_MEM_MB} MB, pilot=$PILOT, model=$MODEL ($MODEL_ARGS), lr domyslny $LR_DEFAULT; bundle=$BUNDLE root=$ROOT"

# --- preflight samozniszczenia: ma zawiesc TERAZ, nie po macierzy (wtedy instancja liczylaby oplate) ----------
if [ "${E005_SELF_DESTRUCT:-0}" = "1" ]; then
  for v in CONTAINER_ID CONTAINER_API_KEY; do   # w sesji SSH moga byc niewidoczne: czytamy z PID 1
    [ -n "${!v:-}" ] || export "$v=$(tr '\0' '\n' </proc/1/environ 2>/dev/null | sed -n "s/^$v=//p")"
  done
  [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ] || { say "SELF_DESTRUCT=1, ale brak CONTAINER_ID/CONTAINER_API_KEY (docs: eksport do /etc/environment). Przerywam przed platna praca."; exit 1; }
  command -v vastai >/dev/null || pip install -q vastai
  vastai show instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" --raw >/dev/null 2>&1 \
    || { say "klucz instancyjny nie dziala (vastai show instance). Przerywam."; exit 1; }
  say "preflight samozniszczenia OK (instancja $CONTAINER_ID); UWAGA: oczekiwanie na RESULTS_ACK (${E005_ACK_TIMEOUT_MIN:-120} min) jest platne wg ceny instancji"
fi

# --- 0. zaleznosci ---------------------------------------------------------------------------------
python -c "import torch,tokenizers,numpy,pyarrow,huggingface_hub" 2>/dev/null || {
  say "instaluje zaleznosci"; pip install -q -r model_ab/pod_requirements.txt; python -c "import torch" 2>/dev/null || pip install -q torch; }

# --- 1. dane ---------------------------------------------------------------------------------------
data_phase() {
  setphase data "korpus, tokenizacja"
  say "kontrola rozlacznosci danych (pliki i rodziny) z manifestami tokenizerow"
  MAN=(); for f in "$BUNDLE"/manifests/*.json; do MAN+=(--manifest "$f"); done
  python -m model_ab.disjoint --spec "$SPEC" "${MAN[@]}" | tee -a "$LOG"   # blad = przerwanie (set -e)
  if [ ! -f "$ROOT/corpus/manifest.json" ]; then
    say "budowa korpusu (pobieranie strumieniowe z HF, bez gated)"
    python -m model_ab.build_corpus --spec "$SPEC" --out "$ROOT/corpus" ${E005_BUDGET_BYTES:+--budget-bytes "$E005_BUDGET_BYTES"} 2>&1 | tee -a "$LOG"
  fi
  say "tokenizacja (rownolegle po tokenizerach, kontrola decode(encode(x))==x co 50. dokument)"
  local pids=() prc=0 pid
  for t in $TOKENIZERS $EXTRA $REF; do
    [ -f "$ROOT/tok/$t/meta.json" ] && continue
    ( python -m model_ab.prepare_tokens --tokenizer "$BUNDLE/tokenizers/$t.json" --corpus "$ROOT/corpus" --out "$ROOT/tok/$t" 2>&1 | tee -a "$ROOT/logs/prep-$t.log" ) &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || prc=1; done   # nie goly `wait`: nie moze zjesc procesu kalibracji
  [ "$prc" = 0 ] || { say "tokenizacja nieudana (patrz logs/prep-*.log)"; return 1; }
  # rownosc bajtow miedzy tokenizerami musi byc z konstrukcji: te same bajty treningu i evalu
  python - "$ROOT" $TOKENIZERS $EXTRA $REF <<'PY'
import json, sys
root, names = sys.argv[1], sys.argv[2:]
m = {n: json.load(open(f"{root}/tok/{n}/meta.json")) for n in names}
tb = {n: v["train_bytes"] for n, v in m.items()}
eb = {n: {d: x["bytes"] for d, x in v["eval"].items()} for n, v in m.items()}
assert len(set(tb.values())) == 1, f"rozne bajty treningu: {tb}"
assert all(e == next(iter(eb.values())) for e in eb.values()), f"rozne bajty evalu: {eb}"
print("OK: bajty treningu i evalu rowne:", next(iter(tb.values())))
for n, v in m.items(): print(n, v["train_tokens"], "tokenow", round(v["train_bytes"] / v["train_tokens"], 3), "B/tok")
import os
for pair in os.environ.get("E005_EQSTEPS", "").split():   # kontrola rownych krokow: X musi miec wiecej krokow niz partner P
    x, p = pair.split(":")
    sx, sp = (m[x]["train_tokens"] - 1) // 131072, (m[p]["train_tokens"] - 1) // 131072
    assert sx > sp, f"kontrola rownych krokow {pair}: {x} ma {sx} krokow, partner {p} ma {sp} (X musi miec wiecej)"
    print(f"kontrola rownych krokow {x}-eqsteps: {sp} krokow (jak {p}) zamiast {sx}")
PY
}

# --- 2. macierz na N GPU --------------------------------------------------------------------------
LR="$LR_DEFAULT"; [ -f "$ROOT/lr.txt" ] && LR="$(cat "$ROOT/lr.txt")"
mbs_for() { # $1 = tokenizer: micro-bs zmierzony w calib (pierwszy bez OOM), a bez calib regula wg pamieci karty (logity 128k = 2x pamieci)
  local f="$ROOT/calib64.json"; case "$1" in *128*) f="$ROOT/calib128.json";; esac
  local m; m=$(python3 -c "import json,sys;print(json.load(open('$f'))['micro_bs'])" 2>/dev/null || true)
  if [ -z "$m" ]; then m=8; [ "$GPU_MEM_MB" -ge 36000 ] && m=16; [ "$GPU_MEM_MB" -ge 60000 ] && m=32; case "$1" in *128*) m=$((m / 2));; esac; fi
  echo "$m"
}
EQSTEPS="${E005_EQSTEPS:-}"
train_job() { # $1 = gpu, $2 = tokenizer, $3 = seed, $4.. = dodatkowe argumenty train.py; nazwa przebiegu = $E005_RUN_NAME (domyslnie tokenizer)
  local gpu=$1 t=$2 s=$3; shift 3
  local name="${E005_RUN_NAME:-$t}" out="$ROOT/runs/${E005_RUN_NAME:-$t}/s$s"
  local mbs; mbs=$(mbs_for "$t")
  CUDA_VISIBLE_DEVICES=$gpu python -m model_ab.train --prepared "$ROOT/tok/$t" --name "$name" --seed "$s" --out "$out" --lr "$LR" \
    --micro-bs "$mbs" --compile --keep-weights --max-shards "$MAXSH" $MODEL_ARGS "$@" 2>&1 | tee -a "$ROOT/logs/train-$name-s$s.log"
}
eq_job() { # kontrola rownych krokow: $1 = gpu, $2 = ramie X, $3 = partner P, $4 = ziarno
  E005_RUN_NAME="$2-eqsteps" train_job "$1" "$2" "$4" --steps-from "$ROOT/tok/$3" --partner "$3"
}
worker() { # kolejka seed-major: kazdy GPU bierze kolejne wolne zadanie (mkdir = atomowa blokada); 128k na koncu
  local gpu=$1
  for s in $SEEDS; do for t in $TOKENIZERS; do
    stopped && return 0
    [ -f "$ROOT/runs/$t/s$s/DONE" ] && continue
    mkdir "$ROOT/locks/$t-s$s" 2>/dev/null || continue
    say "gpu$gpu: start $t seed $s (lr $LR)"
    train_job "$gpu" "$t" "$s" || { say "gpu$gpu: BLAD/STOP $t seed $s (blokada zostaje; wznow po naprawie: rm -r $ROOT/locks/$t-s$s)"; }
  done; done
  for t in $EXTRA; do for s in $SEEDS; do
    stopped && return 0; [ -f "$ROOT/SKIP_EXTRA" ] && return 0
    [ -f "$ROOT/runs/$t/s$s/DONE" ] && continue
    mkdir "$ROOT/locks/$t-s$s" 2>/dev/null || continue
    say "gpu$gpu: start $t seed $s (lr $LR, ramie informacyjne)"
    train_job "$gpu" "$t" "$s" || say "gpu$gpu: BLAD/STOP $t seed $s"
  done; done
  local pair x p   # kontrole rownych krokow na koncu kolejki (krotsze przebiegi wypelniaja ogon)
  for pair in $EQSTEPS; do for s in $SEEDS; do
    x="${pair%%:*}"; p="${pair#*:}"
    stopped && return 0
    [ -f "$ROOT/runs/$x-eqsteps/s$s/DONE" ] && continue
    mkdir "$ROOT/locks/$x-eqsteps-s$s" 2>/dev/null || continue
    say "gpu$gpu: start $x-eqsteps seed $s (kroki jak $p, lr $LR)"
    eq_job "$gpu" "$x" "$p" "$s" || say "gpu$gpu: BLAD/STOP $x-eqsteps seed $s (blokada zostaje: rm -r $ROOT/locks/$x-eqsteps-s$s)"
  done; done
}
train_phase() {
  setphase train "macierz: ziarna $SEEDS, lr $LR"
  for ((g = 0; g < NGPU; g++)); do worker "$g" & done
  wait
  stopped && { say "STOP ($(cat "$ROOT/STOP")): macierz przerwana, stan w ckpt.pt per przebieg"; setphase stopped "$(cat "$ROOT/STOP")"; return 1; }
  for t in $TOKENIZERS; do for s in $SEEDS; do
    [ -f "$ROOT/runs/$t/s$s/DONE" ] || { say "BRAK DONE: $t seed $s"; return 1; }
  done; done
  if [ ! -f "$ROOT/SKIP_EXTRA" ]; then for t in $EXTRA; do for s in $SEEDS; do
    [ -f "$ROOT/runs/$t/s$s/DONE" ] || { say "BRAK DONE: $t seed $s"; return 1; }
  done; done; fi
  local pair; for pair in $EQSTEPS; do for s in $SEEDS; do
    [ -f "$ROOT/runs/${pair%%:*}-eqsteps/s$s/DONE" ] || { say "BRAK DONE: ${pair%%:*}-eqsteps seed $s"; return 1; }
  done; done
}

# --- 2a. pilot LR: 2 tokenizery (nasz i Ani, zeby dobor nie faworyzowal naszego) x 3 LR, 0,25 przebiegu (ziarno 0, poza macierza); 6 zadan na N kartach ----
pilot_phase() {
  [ "$PILOT" = "1" ] || { echo "$LR_DEFAULT" > "$ROOT/lr.txt"; LR="$LR_DEFAULT"; say "pilot wylaczony (kart: $NGPU): LR $LR_DEFAULT (model $MODEL)"; return 0; }
  [ -f "$ROOT/lr.txt" ] && { say "lr.txt istnieje: $(cat "$ROOT/lr.txt")"; return 0; }
  setphase pilot "dobor LR {5e-4,1e-3,2e-3} na 2 tokenizerach"
  local mbs; mbs=$(mbs_for ours-def64)
  local nshards; nshards=$(python -c "import json;print(max(1,len(json.load(open('$ROOT/corpus/manifest.json'))['shards'])//4))")
  local jobs=() t lr; for t in ours-def64 ania-tok64k; do for lr in 5e-4 1e-3 2e-3; do jobs+=("$t $lr"); done; done
  local i=0 j
  for j in "${jobs[@]}"; do
    set -- $j; t=$1; lr=$2; local g=$((i % NGPU)); i=$((i + 1))
    ( [ -f "$ROOT/pilot/$t/lr$lr/DONE" ] || CUDA_VISIBLE_DEVICES=$g python -m model_ab.train --prepared "$ROOT/tok/$t" --name "pilot-$t" --seed 0 \
        --out "$ROOT/pilot/$t/lr$lr" --lr "$lr" --micro-bs "$mbs" --compile --max-shards "$nshards" $MODEL_ARGS --eval-points 0 2>&1 | tee -a "$ROOT/logs/pilot-$t-$lr.log" ) &
    [ $((i % NGPU)) -eq 0 ] && wait
  done
  wait
  stopped && { say "STOP w pilocie"; return 1; }
  python - "$ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); lrs = ["5e-4", "1e-3", "2e-3"]; sc = {}
for lr in lrs:
    v = [json.loads((root / "pilot" / t / f"lr{lr}" / "results.json").read_text())["weighted_bpb_publiczne_rowne"] for t in ("ours-def64", "ania-tok64k")]
    sc[lr] = sum(v) / len(v)
best = min(sc, key=lambda k: (sc[k], k != "1e-3"))  # remis -> 1e-3
(root / "lr.txt").write_text(best + "\n"); (root / "pilot" / "lr_scores.json").write_text(json.dumps(sc, indent=1))
print("pilot LR:", sc, "->", best, "(brzeg siatki!)" if best != "1e-3" else "")
PY
  LR="$(cat "$ROOT/lr.txt")"; say "wybrany LR: $LR"
}

# --- 3. analiza i paczka --------------------------------------------------------------------------
pack_phase() {
  setphase pack "analiza i paczka"
  # czulosc: ewaluacja z kontekstem rownym w bajtach (rejestrowana, tylko eval; wymaga final.pt)
  local i=0 pair x; for t in $TOKENIZERS $EXTRA $(for pair in $EQSTEPS; do echo "${pair%%:*}-eqsteps"; done); do for s in $SEEDS; do
    x="${t%-eqsteps}"   # przebieg X-eqsteps ma tokenizacje tok/X
    ( CUDA_VISIBLE_DEVICES=$((i % NGPU)) python -m model_ab.eval_bytes_ctx --run "$ROOT/runs/$t/s$s" --prepared "$ROOT/tok/$x" --ctx-bytes 6144 2>&1 | tee -a "$LOG" || true ) &
    i=$((i + 1)); [ $((i % NGPU)) -eq 0 ] && wait
  done; done; wait
  python -m model_ab.analyze --results "$ROOT/runs" ${E005_CONTRASTS:+--contrasts "$E005_CONTRASTS"} --out-json "$ROOT/results/analyze.json" | tee "$ROOT/results/analyze.md"
  ( cd "$ROOT" && tar czf results/e005-wyniki.tgz --exclude='*.pt' --exclude='ckpt*' runs logs results/analyze.* corpus/manifest.json tok/*/meta.json )
  ( cd "$ROOT/results" && sha256sum e005-wyniki.tgz > e005-wyniki.tgz.sha256 )
  say "paczka: $ROOT/results/e005-wyniki.tgz ($(du -h "$ROOT/results/e005-wyniki.tgz" | cut -f1)); $(cat "$ROOT/results/e005-wyniki.tgz.sha256")"
}

# --- 4. odbior wynikow i (opcjonalnie) samozniszczenie -----------------------------------------------
deliver_phase() {
  local acked=0 sum; sum=$(cut -d' ' -f1 "$ROOT/results/e005-wyniki.tgz.sha256")
  if [ -n "${E005_DEST:-}" ]; then                      # push: scp na wskazany host i weryfikacja sha256 po stronie odbiorcy
    host="${E005_DEST%%:*}"; dir="${E005_DEST#*:}"
    scp -q "$ROOT/results/e005-wyniki.tgz" "$ROOT/results/e005-wyniki.tgz.sha256" "$E005_DEST/" \
      && [ "$(ssh "$host" sha256sum "$dir/e005-wyniki.tgz" | cut -d' ' -f1)" = "$sum" ] && acked=1 && say "wyslane i zweryfikowane na $host"
  else                                                  # pull: czekamy na plik-potwierdzenie (touch $ROOT/RESULTS_ACK po pobraniu i sprawdzeniu sha256)
    say "czekam na $ROOT/RESULTS_ACK (do ${E005_ACK_TIMEOUT_MIN:-120} min); pobierz paczke (scp/vastai copy), sprawdz sha256, potem: touch $ROOT/RESULTS_ACK"
    for ((i = 0; i < ${E005_ACK_TIMEOUT_MIN:-120}; i++)); do [ -f "$ROOT/RESULTS_ACK" ] && { acked=1; break; }; sleep 60; done
  fi
  if [ "${E005_SELF_DESTRUCT:-0}" = "1" ] && [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ]; then
    if [ "$acked" = 1 ]; then
      say "potwierdzono odbior: niszcze instancje $CONTAINER_ID"
      vastai destroy instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" -y
    else
      say "BRAK potwierdzenia odbioru: zatrzymuje (stop) zamiast niszczyc, dane zostaja (stop nadal nalicza oplate za dysk!)"
      vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
    fi
  else
    say "samozniszczenie wylaczone (E005_SELF_DESTRUCT!=1 albo brak zmiennych Vast); instancja nadal liczy oplate, zniszcz recznie"
  fi
}

calib_phase() {  # JEDNA karta (0), kilka minut na losowych tokenach: CUDA, bf16, torch.compile, micro-bs bez OOM i tok/s (64k i 128k), rownolegle z danymi
  python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'bf16', torch.cuda.is_bf16_supported())" 2>&1 | tee -a "$LOG"
  rm -f "$ROOT/CALIB_DONE" "$ROOT/CALIB_FAILED"
  CUDA_VISIBLE_DEVICES=0 python -m model_ab.bench_speed --micro-bs 32,16,8,4 --n-gpu "$NGPU" --budget-gb "$BUDGET_GB" $MODEL_ARGS --json "$ROOT/calib64.json" ${E005_PEAK_TFLOPS:+--peak-tflops $E005_PEAK_TFLOPS} 2>&1 | tee -a "$ROOT/logs/calib.log" | tee -a "$LOG" \
    || { touch "$ROOT/CALIB_FAILED"; say "calib 64k NIE przeszla"; return 1; }
  if [ -n "$EXTRA" ]; then   # calib 128k tylko gdy jest ramie informacyjne 128k (E-008: brak, oszczednosc minut na karcie 0)
    CUDA_VISIBLE_DEVICES=0 python -m model_ab.bench_speed --micro-bs 16,8,4,2 --vocab 131072 --n-gpu "$NGPU" --budget-gb "$BUDGET_GB" --steps 15 $MODEL_ARGS --json "$ROOT/calib128.json" 2>&1 | tee -a "$ROOT/logs/calib.log" | tee -a "$LOG" \
      || say "calib 128k nie przeszla (pamiec?) - ramie 128k do wylaczenia (SKIP_EXTRA)"
  fi
  [ -f "$ROOT/calib128.json" ] || touch "$ROOT/SKIP_EXTRA"
  touch "$ROOT/CALIB_DONE"
}

# brama kosztu: jednorazowy odczyt straznika (status.py --once) po calib i danych; projekcja > limit => SKIP_EXTRA albo STOP, zanim ruszy pilot/macierz
gate() {
  # dwa odczyty: pierwszy przy projekcji ponad limit tylko rezygnuje z 128k (SKIP_EXTRA), dopiero drugi (juz bez 128k) moze dac STOP
  local k; for k in 1 2; do
    python -m model_ab.status --root "$ROOT" --usd-per-h "$E005_USD_PER_H" --usd-limit "${E005_USD_LIMIT:-30}" --once >>"$ROOT/logs/status.log" 2>&1 || true
  done
  if stopped; then say "BRAMA KOSZTU: STOP ($(cat "$ROOT/STOP")); nie startuje pilota/macierzy"; setphase stopped "$(cat "$ROOT/STOP")"; return 1; fi
  [ -f "$ROOT/SKIP_EXTRA" ] && say "BRAMA KOSZTU: SKIP_EXTRA ($(cat "$ROOT/SKIP_EXTRA")): bez ramienia 128k"
  return 0
}

all_phase() {
  if [ ! -f "$ROOT/CALIB_DONE" ]; then
    setphase calib "calib na karcie 0 rownolegle z danymi (CPU)"
    ( calib_phase ) & CALIB_PID=$!
  fi
  data_phase                                              # karty 1..N-1 czekaja na dane (to praca CPU i sieci)
  if [ -n "${CALIB_PID:-}" ]; then wait "$CALIB_PID" || { say "kalibracja nieudana (CUDA/bf16/compile/pamiec): koniec przed platna macierza"; return 1; }; fi
  [ -f "$ROOT/CALIB_FAILED" ] && return 1
  setphase gate "dane i kalibracja gotowe, brama kosztu"
  gate || return 1
  pilot_phase || return 1
  LR="$(cat "$ROOT/lr.txt")"
  gate || return 1
  train_phase
}

case "$PHASE" in
  calib) setphase calib "bench_speed 64k i 128k na karcie 0"; calib_phase; setphase calib_done "calib64.json i calib128.json w $ROOT" ;;
  data) data_phase ;;
  train) [ -f "$ROOT/lr.txt" ] && LR="$(cat "$ROOT/lr.txt")"; train_phase ;;
  pilot) pilot_phase ;;
  pack) pack_phase ;;
  all) all_phase; pack_phase; setphase done "wyniki w $ROOT/results"; deliver_phase ;;
esac
