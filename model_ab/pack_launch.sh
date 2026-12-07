#!/usr/bin/env bash
# Paczka startowa E-005 (bez kluczy): tokenizery + manifesty rozlacznosci + kod. Wynik: artifacts/e005-launch/{tokenizers,manifests,bundle.tgz,SHA256SUMS}.
# Buduje w katalogu tymczasowym i podmienia wynik dopiero po powodzeniu (nieudane pakowanie nie niszczy poprzedniej paczki).
# Tokenizery i manifesty innych autorow (Ania, v8) sa kopiowane RAZ do trwalego artifacts/e005-src/ (pierwszy raz ze zrodel ANIA/V8, domyslnie scratchpad sesji), potem czytane stamtad.
# WYMIANA KANDYDATA 64k (po E-006): OURS64=sciezka/do/nowy/tokenizer.json model_ab/pack_launch.sh   (jedyny plik do podmiany; w SHA256SUMS zmienia sie tylko linia ours-def64 i bundle.tgz).
# Po wgraniu paczki na pod: E005_REUPLOAD=1 model_ab/start_remote.sh ... (przed startem `all`). Tokenizery 128k (EXTRA128) i nosuper (NOSUPER) wymieniasz tak samo.
# UWAGA: jesli kandydat z E-006 jest trenowany na INNEJ probce niz `train-2-1000-agent`, przebuduj nosuper na tej samej probce i podaj NOSUPER=..., inaczej wraca konfund ilosci danych (K3).
set -euo pipefail
cd "$(dirname "$0")/.."
SP="${SP:-/private/tmp/claude-501/s/549350508815/scratchpad/slayer-tokenizer}"
SRC=artifacts/e005-src
if [ ! -f "$SRC/ania/tokenizer.json" ] || [ ! -f "$SRC/v8/tokenizer.json" ]; then
  A="${ANIA:-$SP/Ania/tok64k}"; V="${V8:-$SP/Arek/Slayer/slayer-v8-64k}"
  mkdir -p "$SRC/ania/corpus" "$SRC/v8/manifests"
  cp "$A/tokenizer.json" "$SRC/ania/tokenizer.json"; cp "$A/corpus/manifest.json" "$A/corpus/excluded.json" "$SRC/ania/corpus/"
  cp "$V/tokenizer.json" "$SRC/v8/tokenizer.json"
  for f in v8_manifest v8_exclude v9base56c_manifest v9d_manifest; do cp "$V/manifests/$f.json" "$SRC/v8/manifests/$f.json"; done
fi
ANIA="$SRC/ania"; V8="$SRC/v8"
EXTRA128="${EXTRA128:-artifacts/e004/tok/def128_1g/tokenizer.json}"   # ramie informacyjne 128k (ten sam przepis 1 GB)
FINAL=artifacts/e005-launch; OUT="$FINAL.tmp"; rm -rf "$OUT"; mkdir -p "$OUT/tokenizers" "$OUT/manifests"
# ours-def64 = przepis przyjety regula E-004 (data1g64: domyslny przepis na 1 GB); do podmiany, jesli E-006 zmieni kandydata
cp "${OURS64:-artifacts/e004/tok/data1g64/tokenizer.json}" "$OUT/tokenizers/ours-def64.json"
cp "$ANIA/tokenizer.json" "$OUT/tokenizers/ania-tok64k.json"
cp "$V8/tokenizer.json" "$OUT/tokenizers/slayer-v8.json"
# nosuper na TYCH SAMYCH 1 GB danych tokenizera co kandydat (bez konfundu ilosci danych): artifacts/e004/nosuper1g64/build.sh
cp "${NOSUPER:-artifacts/e004/nosuper1g64/tok/tokenizer.json}" "$OUT/tokenizers/ours-nosuper64.json"
[ -n "${EXTRA128:-}" ] && cp "$EXTRA128" "$OUT/tokenizers/ours-def128.json"
cp data/manifest.json "$OUT/manifests/ours_manifest.json"
cp "$ANIA/corpus/manifest.json" "$OUT/manifests/ania_manifest.json"; cp "$ANIA/corpus/excluded.json" "$OUT/manifests/ania_excluded.json"
for f in v8_manifest v8_exclude v9base56c_manifest v9d_manifest; do cp "$V8/manifests/$f.json" "$OUT/manifests/$f.json"; done
( cd "$OUT" && shasum -a 256 tokenizers/*.json manifests/*.json > SHA256SUMS )
# kod do tgz (bez cache); kod wchodzi do SHA256SUMS dopiero jako sha samego tgz
tar czf "$OUT/bundle.tgz" --exclude='__pycache__' --exclude='*.pyc' model_ab -C "$OUT" tokenizers manifests
( cd "$OUT" && shasum -a 256 bundle.tgz >> SHA256SUMS )
# sukces: podmien tylko pliki paczki, reszta katalogu (odczyty ofert) zostaje
rm -rf "$FINAL/tokenizers" "$FINAL/manifests" "$FINAL/bundle.tgz" "$FINAL/SHA256SUMS"; mkdir -p "$FINAL"
mv "$OUT/tokenizers" "$OUT/manifests" "$OUT/bundle.tgz" "$OUT/SHA256SUMS" "$FINAL/"; rmdir "$OUT"
cat "$FINAL/SHA256SUMS"
