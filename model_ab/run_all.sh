#!/usr/bin/env bash
# E-005 na podzie GPU: dane -> tokenizacja -> macierz (tokenizer x ziarno) na N GPU -> analiza -> paczka wynikow.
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
#   E005_ACK_TIMEOUT_MIN (120)    E005_PHASE (calib|all|data|train|pack)    E005_PEAK_TFLOPS (szczyt bf16 GPU do MFU w calib)
# Wznawialne: znaczniki DONE per przebieg, zablokowane przebiegi (locks/) zdejmij recznie po awarii: rm -r $E005_ROOT/locks.
set -euo pipefail

BUNDLE="${E005_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
ROOT="${E005_ROOT:-/workspace/e005}"
SEEDS="${E005_SEEDS:-1 2 3}"
TOKENIZERS="${E005_TOKENIZERS:-ours-def64 ania-tok64k slayer-v8 ours-nosuper64}"
EXTRA="${E005_EXTRA_TOKENIZERS:-}"
SPEC="${E005_SPEC:-$BUNDLE/model_ab/data_spec.json}"
MAXSH="${E005_MAX_SHARDS:-0}"
PHASE="${E005_PHASE:-all}"
cd "$BUNDLE"
mkdir -p "$ROOT"/{corpus,tok,runs,locks,logs,results}
LOG="$ROOT/logs/run_all.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
[ "$NGPU" -ge 1 ] || { say "brak GPU (nvidia-smi)"; exit 1; }
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
say "GPU: $NGPU x ${GPU_MEM_MB} MB; bundle=$BUNDLE root=$ROOT"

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
  say "kontrola rozlacznosci danych (pliki i rodziny) z manifestami tokenizerow"
  MAN=(); for f in "$BUNDLE"/manifests/*.json; do MAN+=(--manifest "$f"); done
  python -m model_ab.disjoint --spec "$SPEC" "${MAN[@]}" | tee -a "$LOG"   # blad = przerwanie (set -e)
  if [ ! -f "$ROOT/corpus/manifest.json" ]; then
    say "budowa korpusu (pobieranie strumieniowe z HF, bez gated)"
    python -m model_ab.build_corpus --spec "$SPEC" --out "$ROOT/corpus" 2>&1 | tee -a "$LOG"
  fi
  say "tokenizacja (rownolegle po tokenizerach, kontrola decode(encode(x))==x co 50. dokument)"
  for t in $TOKENIZERS $EXTRA; do
    [ -f "$ROOT/tok/$t/meta.json" ] && continue
    ( python -m model_ab.prepare_tokens --tokenizer "$BUNDLE/tokenizers/$t.json" --corpus "$ROOT/corpus" --out "$ROOT/tok/$t" 2>&1 | tee -a "$ROOT/logs/prep-$t.log" ) &
  done
  wait
  # rownosc bajtow miedzy tokenizerami musi byc z konstrukcji: te same bajty treningu i evalu
  python - "$ROOT" $TOKENIZERS $EXTRA <<'PY'
import json, sys
root, names = sys.argv[1], sys.argv[2:]
m = {n: json.load(open(f"{root}/tok/{n}/meta.json")) for n in names}
tb = {n: v["train_bytes"] for n, v in m.items()}
eb = {n: {d: x["bytes"] for d, x in v["eval"].items()} for n, v in m.items()}
assert len(set(tb.values())) == 1, f"rozne bajty treningu: {tb}"
assert all(e == next(iter(eb.values())) for e in eb.values()), f"rozne bajty evalu: {eb}"
print("OK: bajty treningu i evalu rowne:", next(iter(tb.values())))
for n, v in m.items(): print(n, v["train_tokens"], "tokenow", round(v["train_bytes"] / v["train_tokens"], 3), "B/tok")
PY
}

# --- 2. macierz na N GPU --------------------------------------------------------------------------
train_job() { # $1 = gpu, $2 = tokenizer, $3 = seed
  local gpu=$1 t=$2 s=$3 out="$ROOT/runs/$2/s$3"
  local mbs=8; [ "$GPU_MEM_MB" -ge 36000 ] && mbs=16; [ "$GPU_MEM_MB" -ge 60000 ] && mbs=32
  case "$t" in *128*) mbs=$((mbs / 2));; esac           # logity 128k = 2x pamieci
  CUDA_VISIBLE_DEVICES=$gpu python -m model_ab.train --prepared "$ROOT/tok/$t" --name "$t" --seed "$s" --out "$out" \
    --micro-bs "$mbs" --compile --keep-weights --max-shards "$MAXSH" 2>&1 | tee -a "$ROOT/logs/train-$t-s$s.log"
}
worker() { # kolejka: kazdy GPU bierze kolejne wolne zadanie (mkdir = atomowa blokada)
  local gpu=$1
  for t in $TOKENIZERS $EXTRA; do for s in $SEEDS; do
    [ -f "$ROOT/runs/$t/s$s/DONE" ] && continue
    mkdir "$ROOT/locks/$t-s$s" 2>/dev/null || continue
    say "gpu$gpu: start $t seed $s"
    train_job "$gpu" "$t" "$s" || say "gpu$gpu: BLAD $t seed $s (zostaje blokada; wznow po naprawie)"
  done; done
}
train_phase() {
  for ((g = 0; g < NGPU; g++)); do worker "$g" & done
  wait
  for t in $TOKENIZERS $EXTRA; do for s in $SEEDS; do
    [ -f "$ROOT/runs/$t/s$s/DONE" ] || { say "BRAK DONE: $t seed $s"; return 1; }
  done; done
}

# --- 3. analiza i paczka --------------------------------------------------------------------------
pack_phase() {
  # czulosc: ewaluacja z kontekstem rownym w bajtach (rejestrowana, tylko eval; wymaga final.pt)
  for t in $TOKENIZERS $EXTRA; do for s in $SEEDS; do
    CUDA_VISIBLE_DEVICES=0 python -m model_ab.eval_bytes_ctx --run "$ROOT/runs/$t/s$s" --prepared "$ROOT/tok/$t" --ctx-bytes 6144 2>&1 | tee -a "$LOG" || true
  done; done
  python -m model_ab.analyze --results "$ROOT/runs" --out-json "$ROOT/results/analyze.json" | tee "$ROOT/results/analyze.md"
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

calib_phase() {  # kilka minut na losowych tokenach: prawdziwe tok/s zamiast zalozonego MFU, ZANIM oplacimy macierz
  python -m model_ab.bench_speed --micro-bs "$([ "$GPU_MEM_MB" -ge 60000 ] && echo 32 || ([ "$GPU_MEM_MB" -ge 36000 ] && echo 16 || echo 8))" --n-gpu "$NGPU" ${E005_PEAK_TFLOPS:+--peak-tflops $E005_PEAK_TFLOPS} 2>&1 | tee -a "$LOG"
}

case "$PHASE" in
  calib) calib_phase ;;
  data) data_phase ;;
  train) train_phase ;;
  pack) pack_phase ;;
  all) data_phase; train_phase; pack_phase; deliver_phase ;;
esac
