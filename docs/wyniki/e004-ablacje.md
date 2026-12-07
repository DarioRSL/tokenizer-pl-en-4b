# E-004: nasz tokenizer 64k i 128k, ablacje wg prerejestracji

Regula i siatka: `docs/projekt-tokenizera.md` (sekcje 2-4, poprawki z sekcji 7 i 8). Wpis w dzienniku: `docs/DZIENNIK.md` (E-004). Wszystkie liczby pochodza z wlasnych przebiegow, pliki w `artifacts/e004/` (poza gitem). Procedura pomiaru: `tokenizer-eval --per-doc-csv` (`pd_*.csv`), parowany bootstrap po dokumentach (2000 losowan, ziarno 20261207, te same indeksy dokumentow dla wszystkich wariantow), profil `publiczne-rowne`, kod `artifacts/e004/lib.py` i `step.py`. "Poprawa" = zmiana wazonego (b) B/tok (dodatnia = mniej tokenow na bajt).

## 1. Konfiguracja

- Dane: probka 2 z agentem (PL 35 / EN 28 / kod 25 / agent 7 / matematyka 5, odchylenia ponizej 0,1 pp): 300 MB `data/raw/train-2-300-agent/` i 1 GB `data/raw/train-2-1000-agent/` (ta sama pula wierszy i ziarno, brak niedoborow, `artifacts/e004/fetch_2-*.log`, wpisy `train_samples` w `data/manifest.json`); `tokenizer-fetch-data --verify`: wszystkie sumy OK. Zbior rozwojowy agenta `data/raw/dev/agent_dev.jsonl`: 706 dok., 3,50 MB (glaive 657 dok. / 1,47 MB, SWE-agent 49 dok. / 2,03 MB), pula wierszy nr 3 rozlaczna z probkami 1 i 2 (0 wspolnych grup wierszy), z dev wycieto 31 dokumentow glaive wystepujacych doslownie w plikach treningowych (duplikaty miedzy grupami), po wycieciu 0 trafien w 6 plikach agentowych (`disjointness_from_train_samples` w manifescie). Status: "te same zrodla co trening".
- Narzedzie: `tokenizer-train-super` dostalo `--scope none` (bez superwordow: ten sam regex bazy, cala pojemnosc w bazie, regex w pliku = regex bazy) i `--nl-indent` (`\n` + do 16 spacji/tabow w jednym kawalku, w obu regexach). Testy w `tests/test_superbpe.py`, `tests/test_fetch_agent.py`; `uv run pytest`: 159 zaliczonych, 3 pominiete.
- Wspolne: regex bazy `o200k-nl`, cyfry pojedynczo, NFD 20% dokumentow PL, `--stage2-sample-every 1`, 256 ID specjalnych na koncu 64k. 64k: baza 49152 + 16128 superwordow; 128k osobny: baza 98304 + 32512 superwordow; zagniezdzony: kontynuacja etapu 2 po 64k (baza 48896 scalen + 81664 superwordow, 63% slownika to superwordy).

## 2. Bramki (przed pomiarem kompresji)

Plik `artifacts/e004/gates/<wariant>.json`, zestawienie `python3 artifacts/e004/gates_summary.py`.

| wariant | a odwracalnosc (23 500 dok. + fuzz 20 000) | b nieosiagalne | c wstrzykniecie | NFD (<= 1,10) | decyzja bramek |
|---|---|---:|---|---:|---|
| def64 | OK | 0 | OK | 1,0615 | przechodzi |
| words4_64, super8_64, nlindent64, digits3r64 | OK | 0 | OK | 1,058 / 1,056 / 1,062 / 1,063 | przechodza |
| nfd0_64 | OK | 0 | OK | **1,3592** | **odpada (bramka d)** |
| data1g64 | OK | 0 | OK | 1,0630 | przechodzi |
| nosuper64 | OK | **2** (` I'`, ` you'`) | OK | 1,0448 | **odpada (bramka b)** |
| reg_o200k_none64 | OK | 2 (te same) | OK | 1,0462 | odpada (bramka b), tylko informacyjnie |
| def128, nested128, def128_1g, nested128_1g | OK | 0 | OK | 1,055 / 1,056 / 1,057 / 1,058 | przechodza |
| nosuper128 | OK | 2 | OK | 1,0363 | odpada (bramka b) |

Determinizm: dwie budowy def64 (`def64`, `def64b`) daja ten sam sha256 `tokenizer.json`: a30d55ae2b05244b... (`artifacts/e004/tok/def64*/config.json`). Wszystkie pre-tokenizery to pojedynczy Split z regexem (bramka f).

Dlaczego bez superwordow ma 2 tokeny nieosiagalne: regex o200k lapie ` I'm` jako jeden kawalek (wielka litera plus skrot), wiec BPE uczy sie tokenu ` I'`, ale sam ` I'` regex tnie na ` I` i `'`. W wariantach z superwordami szeroki regex trzyma ` I'` w jednym kawalku, wiec problem nie wystepuje. To cecha zwyklego BPE na tym regexie, nie blad narzedzia.

## 3. Siatka 64k, 300 MB, wzgledem domyslnego (def64: (b) = 4,3311 B/tok)

Pelne tabele per domena: `artifacts/e004/step_singles64.md`, `step_data1g.md`.

| wariant | czas treningu [s] / RSS [GB]* | (b) B/tok | poprawa [95%] | domeny z waga ponizej -2% | decyzja |
|---|---|---:|---|---|---|
| def64 | 541 / 10,7 | 4,3311 | - | - | punkt wyjscia |
| bez superwordow (nosuper64) | 45 / 2,3 | 3,7764 | -12,81% [-12,93; -12,69] | wszystkie 7 | odpada (bramka b, a tez regula) |
| words4_64 | 214 / 9,7 | 4,2568 | -1,72% [-1,74; -1,69] | en_fineweb_edu | odrzucony |
| superwordy 1/8 (super8_64) | 792 / 8,9 | 4,2821 | -1,13% [-1,17; -1,10] | brak | odrzucony (poprawa nie > 0) |
| nlindent64 (os tylko kosztu, sekcja 8) | 900 / 7,9 | 4,4102 | +1,83% [+1,79; +1,86] | brak | NIE PRZYJMOWANY (sekcja 8), koszt raportowany |
| digits3r64 (os tylko kosztu, sekcja 8) | 878 / 7,5 | 4,4722 | +3,26% [+3,10; +3,44] | brak | NIE PRZYJMOWANY (sekcja 8), koszt raportowany |
| nfd0_64 | 835 / 7,4 | 4,3506 | +0,45% [+0,43; +0,47] | brak | odpada (NFD 1,359 > 1,10) |
| dane 1 GB (data1g64) | 2289 / 20,5 | 4,3476 | +0,38% [+0,36; +0,41] | brak | **PRZYJETY przez regule** |
| ablacja regexu: zwykle BPE o200k (reg_o200k_none64) | 51 / 2,3 | 3,8975 | o200k-nl vs o200k: -3,11% [-3,14; -3,07] (nosuper64 wzgledem reg_o200k_none64) | - | informacyjnie |

*Czasy mierzone przy 4-8 trenowaniach naraz na maszynie obciazonej tez innymi sesjami (load 16-26), wiec to gorna granica; RSS z `/usr/bin/time -l` (maximum resident set size), pierwszy pomiar samego def64: 541 s, 10,7 GB (przy 1 GB danych 20,5 GB).

Wartosci Dirichleta (udzial losowych wag po grupach, dla ktorych wariant bije def64; tylko raport): nlindent 93,2%, digits3r 100%, nfd0 96,2%, data1g 100%, pozostale 0%.

Per domena (zmiana B/tok): nlindent daje +8,07% na kodzie i -1,79% na Dzienniku Ustaw, ~0 gdzie indziej; digits3r daje od -0,12% (Wolne Lektury) do +9,87% (Dziennik Ustaw), matematyka +5,29%, kod +1,70%. Dla agent_dev (poza regula): nlindent +1,66%, digits3r +6,31%, nfd0 +0,82%, data1g +0,33%, bez superwordow -24,26%, words4 -1,86%, 1/8 -4,07%.

Kombinacja `d3r_nli64` (digits3r + nl-indent, 300 MB, +5,20% wzgledem def64) zostala wytrenowana PRZED poprawka koordynatora z sekcji 8; nie jest uzywana w regule ani w wyborze, podana tylko dla kompletnosci. Pozostale kombinacje z tymi osiami zatrzymano.

## 4. Procedura "po kolei od najwiekszego"

Pojedyncze zmiany przyjete przez regule i dopuszczone sekcja 8: tylko **dane 1 GB** (+0,38%). nl-indent i cyfry sa poza regula, NFD 0 odpadl na bramce, 1/8 i words4 zostaly odrzucone, bez superwordow odpada. Kombinacji do retrenowania nie ma (jedna zmiana). **Przepis 64k wg reguly: domyslny przepis na 1 GB danych (data1g64)**, (b) = 4,3476 B/tok.

Koszt trzymania domyslnego zamiast osi tylko-kosztowych (ta sama metoda, wzgledem def64): nl-indent +1,83% [+1,79; +1,86], cyfry w grupach po 3 +3,26% [+3,10; +3,44] mozna zyskac; kombinacja obu +5,20% (`d3r_nli64`, patrz wyzej). Decyzja o ich przyjeciu jest poza regula (wymaga testu na modelu).

## 5. Siatka 128k i regula z PROGI.md

Zmiana przyjeta przy 64k (dane 1 GB) przeniesiona na 128k i potwierdzona (`def128_1g`, `nested128_1g`). Zestawienie: `artifacts/e004/final.md`. Wersje 300 MB (wzgledem def64) i 1 GB (wzgledem data1g64):

| zestaw | para | poprawa 64k->128k [95%] | d_model 2560 (X 3,9%) | 3072 (4,7%) | 4096 (6,2%) |
|---|---|---|---|---|---|
| 300 MB osobny | def64 -> def128 | +8,43% [+8,36; +8,50] | oplaca sie | oplaca sie | oplaca sie |
| 300 MB zagniezdzony | def64 -> nested128 | +8,95% [+8,88; +9,02] | oplaca sie | oplaca sie | oplaca sie |
| 1 GB osobny | data1g64 -> def128_1g | +8,64% [+8,57; +8,71] | oplaca sie | oplaca sie | oplaca sie |
| 1 GB zagniezdzony | data1g64 -> nested128_1g | +9,16% [+9,09; +9,23] | oplaca sie | oplaca sie | oplaca sie |

(oplaca sie = dolny koniec przedzialu powyzej progu X.) **Werdykt 128k wg zamrozonej reguly: 128k sie oplaca przy kazdym d_model z zakresu, zarowno osobny, jak i zagniezdzony** (przedzial 95% calkowicie powyzej 6,2%). To argument kosztowy: nie rozstrzyga jakosci modelu, a pilot nie sprawdzil, czy nasze 4,2B ma wlasnie takie d_model (3072 to tylko ilustracja).

Koszt zagniezdzenia (64k jako prefiks 128k, wspolne ID): **brak kosztu w sredniej wazonej, zysk +0,48% [+0,46; +0,50]** (nested128_1g vs def128_1g; identyczny wynik przy 300 MB). To nie jest "darmowe zagniezdzenie": zagniezdzony ma 63% slownika w superwordach (przy osobnym 25%), wiec laczymy dwa czynniki (zagniezdzenie i wiecej superwordow); oddzielic ich nie probowalem. Per domena (1 GB): kod +0,77%, EN +0,78%, matematyka +0,87%, agent_dev +1,00%, ale PL gorzej: Dziennik Ustaw -0,34%, finepdfs -0,48%, fineweb-2 -0,57%, Wolne Lektury -0,75% (zadna domena z waga nie ponizej -2%). Dane 1 GB przy 128k: +0,57% [+0,54; +0,60] (zarowno osobny, jak i zagniezdzony).

Bez superwordow przy 128k (nosuper128): -15,93% [-16,06; -15,78] wzgledem def128; odpada na bramce b (2 tokeny nieosiagalne).

**Wybrane przepisy wg reguly:** 64k = `data1g64` (domyslny przepis, 1 GB), 128k = `nested128_1g` jesli rodzina zagniezdzona jest wymagana (wspolne ID z data1g64; zagniezdzony nie jest gorszy od osobnego), w przeciwnym razie `def128_1g`. Oba przechodza bramki a, b, c i NFD.

## 6. Porownanie informacyjne z v8 i Ania (zbior byl dla Ani strojony; tylko 7 zestawow w regule, agent_dev poza regula)

Wzgledem naszego wyboru (przedzial 95%, `artifacts/e004/step_ref64.md`, `step_ref128.md`, `step_ref128c.md`):

| tokenizer | (b) B/tok | zmiana wzgledem naszego |
|---|---:|---|
| nasz data1g64 | 4,3476 | - |
| slayer-v8 | 4,2601 | -2,01% [-2,22; -1,79] |
| ania-64k | 4,2333 | -2,63% [-2,74; -2,51] |
| nasz nested128_1g | 4,7457 | - |
| nasz def128_1g | 4,7231 | -0,48% wzgledem nested |
| ania-128k | 4,5837 | -3,41% [-3,53; -3,31] wzgledem nested; -2,95% [-3,06; -2,85] wzgledem def128_1g |

Uwaga na wnioskowanie: nasze tokenizery trenowaly na probce z TYCH SAMYCH rodzin zbiorow co zestawy testowe (inne shardy), a v8 i Ania na innych danych i innym korpusie; to nie jest test przepisu. Definicja "wygranej" z sekcji 8 wymaga zbioru koncowego rozlacznego z manifestami wszystkich kandydatow; tego nie sprawdzano (patrz sekcja 8 ponizej). Per domena (zmiana B/tok v8 / Ania 64K wzgledem naszego data1g64): kod -5,6% / -7,1%, EN -3,0% / -2,9%, agent_dev -10,3% / -13,9% (nasz lepszy); Ania lepsza na pl_fineweb2_late +1,9%, pl_wolne_lektury +1,3%, pl_dziennik_ustaw +0,4%; v8 lepszy na pl_dziennik_ustaw +6,7% i math +0,8%. Pelne tabele: `artifacts/e004/step_ref64.md`.

## 7. Metryka granicy promptu (tylko raport, bez wplywu na regule)

`artifacts/e004/boundary.py`, wynik `boundary.md`/`boundary.json`. Do 1000 dokumentow na domene (agent_dev 706), 1 podzial na dokument, ziarno 20261207; odsetek dokumentow, w ktorych `encode(prefiks) + encode(reszta)` != `encode(calosc)`. A: podzial w losowym znaku (zwykle w srodku slowa, wiec wysoki dla wszystkich i malo informacyjny). B: podzial tuz po losowej nowej linii (realna granica promptu).

| domena | A def64 | A nosuper64 | A v8 | A Ania 64K | B def64 | B nosuper64 | B v8 | B Ania 64K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code_python | 76,8 | 72,7 | 73,3 | 73,9 | 18,3 | 0,0 | 17,8 | 17,6 |
| en_fineweb_edu | 80,2 | 76,6 | 82,8 | 80,0 | 0,0 | 0,0 | 0,0 | 0,0 |
| math_finemath | 72,4 | 67,7 | 73,8 | 72,2 | 41,5 | 0,0 | 41,6 | 41,5 |
| pl_dziennik_ustaw | 72,3 | 70,0 | 73,8 | 72,7 | 9,3 | 0,0 | 2,8 | 0,8 |
| pl_finepdfs_edu | 73,1 | 71,2 | 74,0 | 72,6 | 41,5 | 0,0 | 41,5 | 41,5 |
| pl_fineweb2_late | 77,1 | 75,8 | 78,6 | 77,6 | 0,2 | 0,0 | 0,2 | 0,2 |
| pl_wolne_lektury | 70,7 | 68,4 | 71,2 | 71,2 | 28,2 | 0,0 | 27,5 | 28,5 |
| agent_dev | 84,4 | 73,2 | 80,7 | 80,6 | 33,4 | 0,0 | 29,2 | 30,0 |

Wniosek: granica po nowej linii psuje zgodnosc kodowania tam, gdzie superword przechodzi przez granice (def64, v8, Ania maja podobny poziom, bez superwordow 0%). Nie sprawdzano, jaki ma to wplyw na model.

## 8. Zbior koncowy: tylko przygotowanie (nic nie pobrano ani nie zmierzono)

Zrodla z przypietymi rewizjami z `fetch_data.py`; propozycja plikow nieuzytych w treningu, tescie ani dev (metadane plikow z `HfApi.list_repo_files`, 2026-12-07):
- PL web: `HuggingFaceFW/fineweb-2@af9c1333` `data/pol_Latn/train/003_*.parquet` albo `004_*.parquet` (55 plikow w sumie; uzyte: 000_00000 trening, 001_00004 test); PL PDF: `HuggingFaceFW/finepdfs-edu@9cfabe21` `000_00012.parquet` (uzyte 000_00000, 000_00010).
- EN: `HuggingFaceFW/fineweb-edu@87f09149` `sample/100BT/012_*.parquet` (uzyte 000_00000, 013_00000); matematyka: `HuggingFaceTB/finemath@e92b25a6` `finemath-4plus/train-00040-of-00064.parquet` (uzyte 00000, 00010).
- Kod: `codeparrot/codeparrot-clean-train@f4f42bf1` `default/partial-train/0005.parquet` lub dalsze (uzyte 0000-0002, test z `-valid`); kod z 2026 wymaga zrodla spoza obecnych rewizji (do decyzji).
- Agent: SWE-agent `nebius/SWE-agent-trajectories@68195a14` `data/train-00005-of-00012.parquet` lub inne (uzyty 00000); glaive `refs/convert/parquet@8862406f` `default/train/0000.parquet`: zadne grupy z uzytych (19 z 113: wylistowane w manifescie w `row_groups_used` probek i dev), czyli pozostale 94 sa wolne; teksty agentowe spoza danych to osobna decyzja.
- sha256 zbioru ma byc zapisany w dzienniku PRZED pierwszym pomiarem; tu nic nie liczono.

## 9. Ograniczenia

- Jedna probka treningowa, jedno ziarno na wariant; przedzialy obejmuja tylko losowanie dokumentow testowych. Brak pomiaru zmiennosci miedzy probkami (probki 1 i 3 nie wykorzystane do powtorzen).
- 1 GB jest nadzbiorem 300 MB (ta sama pula i ziarno), wiec +0,38% to wplyw wiekszej ilosci tych samych zrodel.
- Zbior rozwojowy byl ogladany w E-001..E-003; agent_dev jest "te same zrodla co trening" i zawyza wszystkie nasze wyniki agenta; nie wchodzi do reguly.
- Przy 128k nie powtarzano wszystkich osi; przeniesiono tylko zmiane przyjeta przy 64k.
- Czasy treningu mierzone na obciazonej maszynie z wieloma procesami.
- Poza regula (sekcja 8 prerejestracji): nl-indent i cyfry grupowane; szkody na modelach (bledy wciec, arytmetyka) nie byly mierzone, a przeniesienie z modeli 1-1,45B na 4,2B to zalozenie koordynatora/zespolu.
- Ablacja regexu zmierzona tylko dla zwyklego BPE; w potoku z superwordami zwykly o200k nie jest zgrubieniem (granica przed `\n`), wiec koszt regexu `o200k-nl` w tym potoku nie jest zmierzony.
- Zbioru koncowego nie mierzono; "wygrana" wg sekcji 8 z kandydatami spoza repo nie jest rozstrzygnieta.
