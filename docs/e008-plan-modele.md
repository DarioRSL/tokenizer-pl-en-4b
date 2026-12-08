# E-008: kontrola skali (30M -> 125M) kosztu superwordow w BPB

Status: WYKONANY 2026-12-08/09 (wyniki: `docs/wyniki/e008-wyniki.md`; zmiany wzgledem planu: sekcja na koncu). Tresc ponizej to plan sprzed przebiegu. Wzorzec: E-007 (`docs/e007-plan-modele.md`, `docs/wyniki/e007-wyniki.md`).

## Pytanie
E-007 na modelu 30M (cialo; 64M razem z embeddingami): P42ns (bez superwordow) bije P42 (z superwordami) o ok. 2,2% BPB przy rownych krokach (czysty efekt tokenizera) i 3,9% przy rownych bajtach.
E-008 pyta tylko o to, czy ta kara maleje z rozmiarem modelu: te same dwa tokenizery, model okolo 4x wiekszy w ciele (85M, 135M razem), ok. 1 mld tokenow na przebieg.
Nie rozstrzyga: modelu 4B, zadan koncowych, domen EU/CHAT/NOTATION (jak E-007).

## Ramiona (6 przebiegow)
| ramie | ziarna | opis |
|---|---|---|
| P42 | 1, 2 | tokenizer z superwordami (rowne bajty) |
| P42ns | 1, 2 | ta sama mieszanka, bez superwordow (rowne bajty, wiecej tokenow i krokow) |
| P42ns-eqsteps | 1, 2 | P42ns, tyle krokow co P42 (czysty efekt tokenizera; harmonogram LR rozciagniety) |

Kontrasty (jak w E-007): `P42ns:P42` (lacznie), rozklad na rowne kroki i efekt dodatkowych krokow z `analyze.py`. Przy 2 ziarnach regule "ten sam znak w kazdym ziarnie" czytamy ostroznie (2 ziarna to slaba kontrola rozrzutu); kluczowe jest porownanie wielkosci efektu z E-007 (-2,2% / -3,9%), nie sama istotnosc.

## Model (preset `125m`, `E005_MODEL=125m`)
GPT-2-small-like, ta sama rodzina co 30M (RMSNorm, RoPE, SwiGLU, tied embeddings), ctx 2048, 131 072 tokenow na krok (jak E-007):

| preset | d_model | warstwy | glowy | d_ff | cialo | razem (64k) | FLOPs/token (6N + uwaga) | LR |
|---|---|---|---|---|---|---|---|---|
| 30m (domyslny, bez flag) | 512 | 8 | 8 | 1792 | 30,42 M | 63,97 M | 484 M | 1e-3 |
| 125m | 768 | 12 | 12 | 2048 | 84,95 M | 135,29 M | 1 038 M (2,14x) | 6e-4 |

d_ff 2048: MLP bramkowany (SwiGLU) ma 3 macierze d x d_ff = 4,72 M na warstwe, tyle co GELU 2 x 768 x 3072 w GPT-2 small. Embeddingi to 37% parametrow (przy 30M 52%). Liczby z `LM.n_params()` (sprawdzone testem).
**LR 6e-4 bez pilota** (`E005_PILOT=0`): LR 1e-3 z pilota E-005 przy d=512 skalowany ~1/szerokosc daje 6,7e-4 przy d=768, a 6e-4 to standard GPT-2 small (AdamW 0,9/0,95, ok. 8 tys. krokow, warmup 2%). Ryzyko: LR nie byl strojony dla 125M; oba ramiona maja ten sam LR, wiec porownanie jest uczciwe, ale ewentualna niestabilnosc (grad_norm w `train_log.jsonl`) trzeba obejrzec w pierwszych krokach (`peek.sh`). Pilot LR ma siatke dla 30M i `run_all.sh` odmawia z `E005_MODEL != 30m` (ustaw `E005_PILOT=0`).
Preset jest zapisany jawnie w `config` i `args` kazdego `results.json` (d_model, n_layers, n_heads, d_ff, lr), wiec `analyze.py` (`check_recipe`) odrzuci mieszanie 30M i 125M w jednej analizie.

## Dane i budzet (`model_ab/data_spec_e008.json`, `E005_SPEC`)
- Budzet: 4,4 GB tekstu na przebieg = P42 ok. 1,03 mld tokenow (7 860 krokow), P42ns ok. 1,14 mld (8 722 kroki). Eval ten sam co w E-007 (te same pliki, ziarno 7, 3 MB na domene), wiec BPB 30M i 125M sa porownywalne na tym samym tekscie.
- **`data_spec.json` (1,4 GB) NIE wystarcza na 4,4 GB**: kod to 25% mieszanki = 1,1 GB, a pula 8 jezykow `the-stack-smol-xl` to 833 MB surowych JSON (przed filtrem licencji i dlugosci), wiec nawet przy 100% retencji maks. ok. 3,2 GB calosci, a realnie (retencja 60-85% wg `docs/e005-plan-modele.md`, niezmierzona) 1,9-2,6 GB. Agent: 2 shardy SWE (ok. 13,3 tys. wierszy, w E-007 59% przechodzi filtr dlugosci) daja ok. 270 MB przy potrzebnych 308 MB. PL, EN i math maja zapas (parquet 4,8 GB + 1,2 GB; 2,2 GB; 0,29 GB przy potrzebnych ok. 1,5 GB / 1,2 GB / 0,22 GB tekstu; to oszacowanie z rozmiarow plikow, nie pomiar).
- Rozwiazanie w `data_spec_e008.json` (`data_spec.json` bez zmian): 17 dodatkowych jezykow `the-stack-smol-xl` w kodzie (typescript, go, rust, kotlin, scala, sql, shell, lua, dart, perl, powershell, r, groovy, haskell, makefile, dockerfile, cmake; +1 464 MB surowych, razem 2 297 MB, wymagana retencja >= 48%), wagi = rozmiar pliku jak w E-007; agent: dodane shardy SWE 00005 i 00006. `disjoint.py` z manifestami z paczki E-007 (56 par plik/repo): 0 naruszen. Cena: skladnik jezykowy kodu rozni sie od E-007 (python/js/java/c/c++/c#/php/ruby to ok. 36% bajtow kodu zamiast 100%); mieszanka domen (PL 35 / EN 28 / kod 25 / agent 7 / math 5) i eval bez zmian. Obie ramiona widza dokladnie ten sam tekst, ale porownanie ze skala 30M ma ten dodatkowy konfund danych (zapisac w wynikach).
- Retencja kodu nie jest zmierzona. Kod jest budowany pierwszy (`pool_order`), wiec `NIEDOBOR` widac w pierwszych minutach fazy `data`, przed jakakolwiek platna praca GPU (ale po starcie instancji). Wtedy ponow z mniejszym budzetem bez przepakowywania: `E005_BUDGET_BYTES=<pula kodu / 0,25>` (np. 3000000000 daje ok. 0,7 mld tokenow P42), przez `start_remote.sh`.
- Czas fazy `data` (skalowanie z E-007: 8 min korpus + 2 min tokenizacja przy 1,4 GB): ok. 25 min korpus + 7 min tokenizacja, razem ok. 35-45 min; `build_corpus` trzyma pule w RAM (ok. 4,4 GB tekstu plus surowe JSON kodu, rzedu 20 GB), potrzebne >= 32 GB RAM (oferta 4x A100 z E-007 miala 193 GB).

## Dysk: `--disk 100`
Korpus 4,4 GB + tokeny uint32 dla 2 tokenizerow ok. 8,7 GB (4,1 + 4,6) + checkpointy `ckpt.pt` ok. 1,6 GB na aktywny przebieg (model + stan Adama; zapis przez `.tmp` chwilowo podwaja, najgorzej ok. 19 GB przy 6 kartach) + `final.pt` 6 x 0,54 GB + obraz i cache `torch.compile` ok. 10 GB = do ok. 45 GB. Domyslne 80 GB wystarcza; zalecane `--disk 100` dla zapasu (cena dysku jest w `dph_total`).

## Przepustowosc, pamiec, czas, koszt (oszacowanie, nie pomiar)
Skalowanie z kalibracji E-007 (A100 PCIe 40 GB, 30M: micro-bs 32, 263 893 tok/s na karte, 21,8 GiB; przebieg 328 M tokenow = 22,5 min, w tym ok. 1,8 min kompilacji i ewaluacji):
- FLOPs/token wg konwencji `budget.ModelShape` (6 x (cialo + macierz wyjsciowa) + 12 L d ctx): 125M / 30M = 2,14x. Zalozenie A (to samo MFU, ok. 41% szczytu bf16): 263 893 / 2,14 = **123 tys. tok/s na karte**. B: +10% MFU (wieksze macierze) = 135 tys.; C: -15% = 105 tys.
- Pamiec: stan treningu (wagi, gradienty, Adam) ok. 2,2 GB; aktywacje rosna ok. 3,4x na token wzgledem 30M, logity (64k) nie zaleza od modelu. Ekstrapolacja z 21,8 GiB przy micro-bs 32 (30M): micro-bs 32 na 125M prawdopodobnie NIE miesci sie w 40 GB (ok. 45 GiB), **micro-bs 16 powinien** (ok. 25-32 GiB); `bench_speed` (`--micro-bs 32,16,8,4`) w fazie calib wybiera pierwszy bez OOM. Na H100 80 GB: 32. Do potwierdzenia w calib.
- Przebieg: P42 = 1,03 mld / 123 tys. tok/s = 2,32 h + 0,1 h (kompilacja, 5 ewaluacji, ewaluacja koncowa) = 2,42 h; P42ns 2,68 h; P42ns-eqsteps 2,42 h. Razem 6 przebiegow ok. **15,1 GPU-h** (B: 13,7; C: 17,6).
- Kolejka (`run_all.sh`: P42 s1, P42ns s1, P42 s2, P42ns s2, potem eqsteps s1, s2; jeden przebieg na karte). Wall = start 1,0 h (instancja, zaleznosci, dane 0,6-0,75 h) + trening + pack 0,25 h:

| karty | wall trening | wall calosci (A / B / C) | cena $/h (zalozenie) | koszt calosci A (B-C) | wykorzystanie |
|---|---|---|---|---|---|
| 3 x A100 PCIe 40 GB | 5,1 h | 6,4 / 5,9 / 7,2 h | 1,83 | 11,6 $ (10,8-13,2) | 98% |
| 4 x A100 | 4,85 h (2 fale: eqsteps czekaja) | 6,1 / 5,7 / 6,9 h | 2,45 (oferta z E-005/E-007) | 14,9 $ (13,9-17,0) | 78% |
| 6 x A100 | 2,68 h (jedna fala) | 3,9 / 3,7 / 4,4 h | 3,67 | 14,4 $ (13,5-16,1) | 94% |
| 8 x A100 | 2,68 h (2 karty bezczynne) | 3,9 / 3,7 / 4,4 h | 4,90 | 19,3 $ (18,1-21,5) | 70% |
| 4 x H100 80 GB (2,25x) | 2,3 h | 3,5 h | ? | 3,5 h x cena | 78% |
| 6 x H100 | 1,25 h | 2,5 h | ? | 2,5 h x cena | 94% |

Cena A100 = 2,45/4 = 0,61 $/GPU-h z oferty E-005 (z dyskiem 80 GB); oferty 3, 6 i 8 kart i ceny H100 nie byly sprawdzane (liniowa ekstrapolacja). H100: czas treningu uczciwie ok. 2-2,5x krotszy, ale koszt calosci nizszy niz A100 tylko gdy cena H100 < ok. 1,4 $/GPU-h (2,25 x 0,61); zysk to glownie czas zegarowy. Limit kosztu: 30 USD (`start_remote.sh`, 4. argument) wystarcza dla kazdego wiersza A100 z zapasem; straznik (`status.py`) tnie przy projekcji > 97% limitu i przy wydatku >= 95%.
Najtanszy: 3-4 karty (A100), najszybszy sensowny: 6 kart w jednej fali. Z 4 kartami wall rosnie o ok. 2,2 h, bo dwa przebiegi eqsteps czekaja na wolna karte. Z 8 kartami nic nie zyskujemy (6 zadan).

## Zmiany w kodzie wzgledem E-007 (surgical, domyslne zachowanie bez zmian)
- `model_ab/budget.py`: `PRESETS` (30m, 125m), `preset`, `preset_shape`, `preset_args`; CLI `python -m model_ab.budget {args|lr} <preset>`.
- `run_all.sh`: `E005_MODEL` (walidacja przed platna praca) przechodzi jako flagi `--d-model --n-layers --n-heads --d-ff` do `train.py` (przebiegi rownych bajtow i eqsteps, pilot) i `bench_speed.py` (calib, wiec micro-bs jest dobierany dla wlasciwego modelu); LR z presetu albo `E005_LR`, w tym `lr.txt` przy `E005_PILOT=0`; pilot "auto" tylko dla 30m; `E005_BUDGET_BYTES`; domyslne `E005_TOKENS_PER_RUN` liczone z `E005_BUDGET_GB` (ETA przed tokenizacja); calib 128k pomijany bez ramienia 128k.
- `bench_speed.py`: flagi rozmiaru modelu (domyslne = 30M), zapis modelu w `calib64.json`.
- `build_corpus.py`: `--budget-bytes`. `watch.py`: `E005_DATA_MAX_MIN` (domyslnie 90; dla E-008 szacunek 35-45 min, wiec zostaje 90). `status.py`: bez zmian (ETA z mierzonego tok/s; `E005_OVERHEAD_H` przekazywane przez `start_remote.sh`, dla E-008 ok. 1,0).
- `start_remote.sh`: przekazuje `E005_MODEL E005_LR E005_SPEC E005_BUDGET_BYTES E005_TOKENS_PER_RUN E005_OVERHEAD_H`. `pack_launch_e007.sh`: katalog wyjsciowy z `E005_TAG`.
- Testy: `tests/test_model_ab.py` (presety, parametry, CLI, suchy przebieg `train.py` na CPU z flagami 125m i kontrola `check_recipe`).

## Uruchomienie (szablon wzorowany na E-007)
```bash
cd /Users/dariosl/Developer/tokenizer-e007
# 1. paczka (te same tokenizery P42 i P42ns co w E-007; spec E-008 przechodzi kontrole rozlacznosci)
E005_TAG=e008 SPEC=model_ab/data_spec_e008.json \
ARMS="P42=$PWD/artifacts/e007-launch/tokenizers/P42.json P42ns=$PWD/artifacts/e007-launch/tokenizers/P42ns.json" \
MANIFESTS="$(ls $PWD/artifacts/e007-launch/manifests/*.json | tr '\n' ' ')" model_ab/pack_launch_e007.sh
# 2. instancja (oferta wg aktualnego wyszukiwania; --disk 100; sprawdz saldo i cudze instancje jak w E-005, sekcja 12)
KEY=$(cat ~/.config/vast_ai_fabryka.key)
vastai create instance <OFERTA> --api-key "$KEY" --image pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel --disk 100 --ssh --direct --cancel-unavail \
  --label "Dario | s-<id> | tokenizer E-008 skala 125M | <data>" \
  --onstart-cmd 'apt-get update -qq && apt-get install -y -qq tmux rsync; mkdir -p /workspace/e008; touch /workspace/e008/ONSTART_DONE'
USDH=$(vastai show instance <ID> --api-key "$KEY" --raw | python3 -c "import json,sys;print(round(json.load(sys.stdin)['dph_total'],4))")
# 3. start (calib na karcie 0 rownolegle z danymi; pilot wylaczony, LR 6e-4 z presetu)
E005_TAG=e008 E005_MODEL=125m E005_PILOT=0 E005_TOKENIZERS="P42 P42ns" E005_EQSTEPS="P42ns:P42" E005_CONTRASTS="P42ns:P42" E005_SEEDS="1 2" \
E005_SPEC=/workspace/e008-bundle/model_ab/data_spec_e008.json E005_BUDGET_GB=4.4 E005_OVERHEAD_H=1.0 \
model_ab/start_remote.sh <ID> $USDH all 30
# 4. straznik (osobna konsola)
E005_TAG=e008 E005_WATCH_LOG=artifacts/e008-run/watch.log model_ab/watch.sh <ID> 30 $USDH
# podglad: E005_TAG=e008 model_ab/peek.sh <ID>
```
Po `NIEDOBOR` w `logs/run_all.log`: skasuj `/workspace/e008/corpus` (jesli powstal) i ponow krok 3 z `E005_BUDGET_BYTES=<pula kodu / 0,25>`.
Co sprawdzic w pierwszych minutach (`peek.sh`): `calib64.json` (micro_bs 16 oczekiwane, tok/s ok. 105-135 tys., pamiec szczytowa), potem w treningu `grad_norm` i `loss` pierwszych krokow (stabilnosc przy LR 6e-4, bez pilota).
Analiza po pobraniu wynikow: `python -m model_ab.analyze --results e008/runs --contrasts "P42ns:P42"` (opcjonalnie razem z `e007` tylko jako osobna tabela, NIE w jednej analizie: receptura rozna, `check_recipe` to wykryje).

## Zmiany wzgledem planu (po przebiegu, 2026-12-09)
- **Budzet korpusu zmniejszony z 4,4e9 do 4,0e9 B** (`E005_BUDGET_BYTES`). Pula kodu po filtrach miala 1 007 664 622 B z wymaganych 1,1e9 (NIEDOBOR, retencja kodu byla niezmierzona w planie).
  Skutek: P42 7221 krokow (946,5 M tokenow), P42ns 7992 kroki (1047,5 M tokenow) zamiast 7860 i 8722.
- **Straznik kosztu podniesiony w trakcie z 16 do 20 USD** (limit 30 USD z planu dotyczyl `start_remote.sh`), bo projekcja chwilowo skakala przy spadkach przepustowosci. Koszt E-008 ok. 9,5 USD (2x A100 PCIe 40 GB, 1,313 USD/h), czyli 2 karty zamiast 3-6 z tabeli powyzej.
- **E-008b (nie w planie):** dodane ramiona v0.1-64k i L_nl na tym samym korpusie i tej samej recepturze w osobnym podzie (ok. 6,4 USD); pierwsza runda zatrzymana przez straznik kosztu (limit 9 USD) i wznowiona z `ckpt.pt` z limitem 12 USD.
- **Benchmarki zadaniowe (19 zadan)** uruchomione po treningu na podach, fp32; wagi `final.pt` pobrane lokalnie poza gitem. Opis w `docs/wyniki/e008-wyniki.md`.
