# E-007: test modelowy kandydatow 64k (v0.1, L_nl, zwyciezca rundy 5 i jego wariant bez superslow)

Status: SZKIC (kod gotowy i przetestowany bez GPU; zadna instancja nie byla startowana). Wzorzec: E-005 (`docs/e005-plan-modele.md`, `docs/wyniki/e005-modele.md`).

## Co sie zmienia wzgledem E-005 (kod, bez zmiany receptury)
- Dowolna lista ramion: `model_ab/pack_launch_e007.sh` (ARMS="nazwa=sciezka ...", MANIFESTS=...), `E005_TAG=e007`, `E005_TOKENIZERS`, `E005_REF_TOKENIZERS`, `E005_CONTRASTS` przechodza przez `start_remote.sh` na pod.
- Kontrola rownych krokow: `train.py --steps-from <tok/P> --partner P` (albo `--max-steps N`), w `run_all.sh` przez `E005_EQSTEPS="X:P"`; przebieg `X-eqsteps`, harmonogram LR rozciagniety na N krokow, wyniki z `control` w results.json.
- Analiza (`analyze.py`): domeny PL pierwsze, wiersze wg PL rosnaco, kroki i tokeny trenowane per ramie, B/tok; rozklad konfundu krokow (lacznie = rowne kroki + efekt dodatkowych krokow); kontrole: rownosc bajtow (tylko przebiegi rownych bajtow), identycznosc receptury, kroki kontroli = kroki partnera, opcjonalnie zgodnosc sha256 shardow korpusow przy ponownym uzyciu.

## Ponowne uzycie przebiegow E-005 (warunki, wszystkie naraz)
1. Ten sam plik tokenizera (sha256). `ours-def64` z E-005 = `release-v0.1/pl-en-64k/tokenizer.json` (7681a765...), wiec v0.1 wolno wziac z E-005; `ours-nosuper64` tez. L_nl i ramiona rundy 5: nie.
2. Ten sam korpus tresciowo: `data_spec.json` bez zmian, te same rewizje zrodel, ziarno 7, ten sam sha256 kazdego shardu (`analyze.py --corpus-manifest e005/corpus/manifest.json --corpus-manifest e007/corpus/manifest.json`).
3. Te same ziarna 1,2,3 (kolejnosc shardow zalezy tylko od ziarna) i te same bajty evalu / dokumenty evalu (kontrola w analyze).
4. Ta sama receptura: model 512/8/8/1792, ctx 2048, 131072 tok/krok, LR 1e-3 (`E005_PILOT=0`), warmup 0,02, final 0,1, wd 0,1, clip 1,0 (`check_recipe`).
5. Ten sam kod treningu/ewaluacji (E-005 nie zapisal sha gita: `git: unknown`; zmiany w train.py sa wylacznie dodatkowe i nie zmieniaja sciezki bez `--steps-from`).
Gdy cokolwiek nie gra: trenowac ponownie w tym samym podzie (koszt: +3 przebiegi na ramie).

## Uruchomienie
Patrz naglowek `model_ab/pack_launch_e007.sh` i `model_ab/start_remote.sh`. Analiza po pobraniu wynikow:
`python -m model_ab.analyze --results e007/runs --results e005/runs --include "..." --rename ours-def64=v0.1-64k --corpus-manifest ... --corpus-manifest ... --contrasts "a:b ..."`.
