#!/usr/bin/env bash
# Paczka startowa E-005 (bez kluczy): tokenizery + manifesty rozlacznosci + kod. Wynik: artifacts/e005-launch/{tokenizers,manifests,bundle.tgz,SHA256SUMS}.
# Sciezki zrodlowe do tokenizerow innych autorow nadpisz zmiennymi ANIA, V8, EXTRA128 (domyslne: scratchpad sesji).
set -euo pipefail
cd "$(dirname "$0")/.."
SP="${SP:-/private/tmp/claude-501/s/549350508815/scratchpad/slayer-tokenizer}"
EXTRA128="${EXTRA128:-artifacts/e004/tok/def128_1g/tokenizer.json}"   # ramie informacyjne 128k (ten sam przepis 1 GB)
ANIA="${ANIA:-$SP/Ania/tok64k}"; V8="${V8:-$SP/Arek/Slayer/slayer-v8-64k}"
OUT=artifacts/e005-launch; rm -rf "$OUT"; mkdir -p "$OUT/tokenizers" "$OUT/manifests"
# ours-def64 = przepis przyjety regula E-004 (data1g64: domyslny przepis na 1 GB); do podmiany, jesli E-006 zmieni kandydata
cp artifacts/e004/tok/data1g64/tokenizer.json "$OUT/tokenizers/ours-def64.json"
cp "$ANIA/tokenizer.json" "$OUT/tokenizers/ania-tok64k.json"
cp "$V8/tokenizer.json" "$OUT/tokenizers/slayer-v8.json"
cp artifacts/e004/tok/nosuper64/tokenizer.json "$OUT/tokenizers/ours-nosuper64.json"
[ -n "${EXTRA128:-}" ] && cp "$EXTRA128" "$OUT/tokenizers/ours-def128.json"
cp data/manifest.json "$OUT/manifests/ours_manifest.json"
cp "$ANIA/corpus/manifest.json" "$OUT/manifests/ania_manifest.json"; cp "$ANIA/corpus/excluded.json" "$OUT/manifests/ania_excluded.json"
for f in v8_manifest v8_exclude v9base56c_manifest v9d_manifest; do cp "$V8/manifests/$f.json" "$OUT/manifests/$f.json"; done
( cd "$OUT" && shasum -a 256 tokenizers/*.json manifests/*.json > SHA256SUMS )
# kod do tgz (bez cache); kod wchodzi do SHA256SUMS dopiero jako sha samego tgz
tar czf "$OUT/bundle.tgz" --exclude='__pycache__' --exclude='*.pyc' model_ab -C "$OUT" tokenizers manifests
( cd "$OUT" && shasum -a 256 bundle.tgz >> SHA256SUMS && cat SHA256SUMS )
