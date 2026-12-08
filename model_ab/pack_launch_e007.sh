#!/usr/bin/env bash
# Paczka startowa E-007 (bez kluczy): dowolna lista ramion (nazwa=sciezka do tokenizer.json) + manifesty danych tokenizerow (kontrola rozlacznosci).
# Wynik: artifacts/${E005_TAG:-e007}-launch/{tokenizers,manifests,bundle.tgz,SHA256SUMS}; nieudane pakowanie nie niszczy poprzedniej paczki.
# Uzycie:
#   ARMS="v0.1-64k=/abs/v01/tokenizer.json L_nl=/abs/L_nl/tokenizer.json R5-win=/abs/.. R5-win-nosuper=/abs/.." \
#   MANIFESTS="/abs/data/manifest.json /abs/tokenizer-v02/data/manifest_v02.json ..." model_ab/pack_launch_e007.sh
# Nazwy ramion: [A-Za-z0-9._-], bez spacji, bez konca "-eqsteps" (zarezerwowany), bez ciagu "128" (run_all/status wybieraja po nim micro-bs i koszt ramienia 128k), unikalne. Kazdy tokenizer musi miec <|bos|> (prepare_tokens to sprawdza).
# MANIFESTS: manifesty danych, na ktorych uczono KAZDY tokenizer z listy ARMS (rozlacznosc ze specyfikacja danych: model_ab/disjoint.py);
# brak manifestu ramienia = brak dowodu rozlacznosci, wiec skrypt wymaga niepustej listy i odpala disjoint lokalnie przed pakowaniem.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ARMS:?ARMS=\"nazwa=sciezka ...\"}"; : "${MANIFESTS:?MANIFESTS=\"manifest.json ...\"}"
PY="${PYTHON:-python3}"; SPEC="${SPEC:-model_ab/data_spec.json}"
seen=" "; for a in $ARMS; do
  n="${a%%=*}"; f="${a#*=}"
  [[ "$a" == *=* && "$n" =~ ^[A-Za-z0-9._-]+$ && "$n" != *-eqsteps && "$n" != *128* ]] || { echo "zla nazwa ramienia: $a"; exit 1; }
  [[ "$seen" != *" $n "* ]] || { echo "powtorzone ramie: $n"; exit 1; }
  [ -f "$f" ] || { echo "brak pliku tokenizera: $f"; exit 1; }
  seen="$seen$n "
done
MARGS=(); for m in $MANIFESTS; do [ -f "$m" ] || { echo "brak manifestu: $m"; exit 1; }; MARGS+=(--manifest "$m"); done
PYTHONPATH=. "$PY" -m model_ab.disjoint --spec "$SPEC" "${MARGS[@]}"   # blad = przerwanie przed pakowaniem
FINAL="artifacts/${E005_TAG:-e007}-launch"; OUT="$FINAL.tmp"; rm -rf "$OUT"; mkdir -p "$OUT/tokenizers" "$OUT/manifests"
for a in $ARMS; do cp "${a#*=}" "$OUT/tokenizers/${a%%=*}.json"; done
i=0; for m in $MANIFESTS; do i=$((i + 1)); cp "$m" "$OUT/manifests/m$i-$(basename "$m")"; done
( cd "$OUT" && shasum -a 256 tokenizers/*.json manifests/*.json > SHA256SUMS )
tar czf "$OUT/bundle.tgz" --exclude='__pycache__' --exclude='*.pyc' model_ab -C "$OUT" tokenizers manifests
( cd "$OUT" && shasum -a 256 bundle.tgz >> SHA256SUMS )
rm -rf "$FINAL/tokenizers" "$FINAL/manifests" "$FINAL/bundle.tgz" "$FINAL/SHA256SUMS"; mkdir -p "$FINAL"
mv "$OUT/tokenizers" "$OUT/manifests" "$OUT/bundle.tgz" "$OUT/SHA256SUMS" "$FINAL/"; rmdir "$OUT"
cat "$FINAL/SHA256SUMS"
