# E-003: kandydaci w klasach rozmiaru, wazony benchmark z bootstrapem

Status: wpis powstal PO przebiegu (hipoteza i podzial na klasy zadane z gory w zleceniu, ale nie zapisane w dzienniku przed pomiarem). Jedno uruchomienie, jedno ziarno treningu naszych tokenizerow (E-001), publiczne zestawy testowe, bez domeny agent. Surowe dane: `artifacts/e003/` (poza gitem). Poprzedni krok: `docs/wyniki/e002-szkic.md`.

## 1. Konfiguracja

**Pytanie.** Jak 21 tokenizerow (Slayer v8, rodzina Ani 64K/128K/160K/200K, nasze E-001 32k/64k/100k/128k, 12 znanych modeli) wypada na tych samych 7 publicznych zestawach testowych, liczone wazonym benchmarkiem (`docs/benchmark-wazony.md`), i czy zamrozona regula oplacalnosci 128k z `PROGI.md` (nie zmieniana) rozstrzyga dla rodziny Ani i dla naszej.

**Tokenizery** (tylko pliki `tokenizer.json`, ladowane biblioteka `tokenizers`; nic z cudzych repozytoriow nie bylo uruchamiane; pelna lista sha256 w sekcji 9). Zrodla: klon `https://github.com/slayerlabs/tokenizer` (commit `e3291b30cd4c`, 2026-12-07; brak licencji, nic z klonu nie kopiujemy do repo, tylko linki) dla Slayer v8 (`Arek/Slayer/slayer-v8-64k/tokenizer.json`) i rodziny Ani (`Ania/tok64k/tokenizer.json`, `tokenizer-128k.json`, `-160k`, `-200k`); `artifacts/e001/tok-{32k,64k,100k,128k}` (nasze, zwykle BPE o200k, pilot 300 MB); pliki znanych modeli pobrane wczesniej (qwen3, deepseekv3, llama31 = wersja unsloth, llama4, gemma3 = wersja unsloth, nemo, glm45, phi4, bielik2, olmo2, lfm2, gptoss). Sha256 plikow lfm2, llama31, qwen3, gemma3 i nemo sa zgodne z sha256 w `Ania/tok64k/bench/tokenizers.json` (te same pliki co u autorki); plik bielik2 ma inny sha256 niz jej `bielik_11b_v3` (B/tok rozni sie o 0,04% lub mniej, zob. sekcja 2).

Pominiete: `pllum2` i `pllum3` (slownik i lista scalen identyczne z `llama31_unsloth` i `nemo`; pllum2 rozni sie tylko tokenami dodanymi, pllum3 nie rozni sie niczym, sprawdzone na slowniku, scaleniach, pre-tokenizerze i added_tokens); `bielik3`, `bielik3b`, `bielik3c`, `gemma3`, `kimik2`, `llama31`, `pllum`, `qwen35` (pliki 15-144 B, nie sa poprawnym JSON; dla Gemmy i Llamy uzyto wersji unsloth). `olmo2` i `phi4` maja ta sama liste scalen i pre-tokenizer i roznia sie tylko tokenami dodanymi, wiec daja identyczne B/tok na kazdym zestawie; w rankingu licza sie jako jeden tokenizer (dwa wiersze, ten sam wynik).

**Zestawy testowe.** 7 plikow `data/raw/test/*.jsonl`, 23 500 dokumentow, te same co w E-001 i E-002 (odtworzone wlasnym kodem wg procedury z `tokbench.py` Arka). Dokument = jeden rekord; B/tok liczone z sum bajtow i tokenow (nie srednia ze srednich).

**Kodowanie.** Wszedzie `add_special_tokens=False`; bajty to `len(text.encode("utf-8"))` z tekstu, nie z tokenow (Gemma i Bielik maja `byte_fallback`, wiec liczba bajtow z tokenow bylaby bledna). Post-processory dodajace BOS przy zwyklym `encode`: bielik2 (`<s>`), gemma3 (`<bos>`), llama31 i llama4 (`<|begin_of_text|>`), nemo (`<s>`), lfm2 (`<|startoftext|>`); sprawdzone na zdaniu: np. bielik2 16 tokenow z BOS wobec 15 bez. Normalizery: qwen3 NFC, gemma3 Replace (spacja na znak podkreslenia metaspace), bielik2 Sequence; nie zmieniaja liczenia bajtow (liczymy z oryginalnego tekstu). **Zmiana kodu:** `evaluate.measure_file` (tabele `tokenizer-eval` i `eval.json`) liczyl wczesniej tokeny razem z BOS; teraz uzywa `add_special_tokens=False`, tak jak `write_per_doc_csv` (dla tokenizerow E-001 bez post-processora wynik sie nie zmienia). Nowy test w `tests/test_evaluate_perdoc.py`. Wszystkie liczby tego wpisu pochodza z `per_doc.csv` (bajty z oryginalnego tekstu); `eval.json` liczy bajty po NFC i sluzy tylko do sprawdzenia odwracalnosci i rozmiarow slownikow.

**Profile wag** (`configs/wagi/`, wszystkie status "przyklad", nie decyzja zespolu): `publiczne-rowne`, `publiczne-kod-mocny`, `publiczne-pl-mocny` (z E-002) oraz nowy `ania-vocab-cost` z mieszanka z `https://github.com/slayerlabs/tokenizer/blob/main/Ania/tok64k/code/vocab_cost.py` (linia 14, slownik `DOMAINS`; w kodzie opisana jako "assumed pretraining mix", czyli zalozona mieszanka autorki, nie pomiar): PL 35, EN 30, kod 18, agent 10, matematyka 7. **Nasze zestawy nie maja domeny agent.** `weighted.py` dla domeny z waga > 0, ktorej nie ma w wynikach, zglasza blad (`ValueError`), a nie cicho ja pomija; dlatego waga agenta (10) jest w pliku POMINIETA, a pozostale cztery grupy (suma 90) normalizuje `normalizuj` do 100: PL 38,9%, EN 33,3%, kod 20,0%, matematyka 7,8%. Wewnatrz grupy PL cztery zestawy po rowno, kod to sam Python. Skutek: profil nie mierzy agenta, a tokenizery Slayer i Ani trenowano z 10-11% danych agentowych (ich zysk na agencie jest poza naszym pomiarem).

**Metoda.** (b) = wazona srednia harmoniczna B/tok (`weighted.agreguj`). Przedzialy: bootstrap sparowany po dokumentach, 2000 prob, ziarno 20261207, te same indeksy dokumentow dla wszystkich tokenizerow, wagi stale (jak `weighted.bootstrap_dokumenty`, ale w numpy: czysty Python dla 21 tokenizerow bylby zbyt wolny; `artifacts/e003/analiza.py`). Dirichlet: `weighted.odpornosc_dirichlet`, 10 000 losowan po grupach pl/en/kod/math, alfa 1. Kontrola zgodnosci: oficjalne `tokenizer-weighted` uruchomione osobno dla kazdej klasy i profilu (`--bootstrap 2000 --prob 10000`, baza = lider klasy; `artifacts/e003/wazone_*`) daje te same wyniki punktowe (roznica 0,00000%), te same werdykty w 64 porownanych przedzialach (granice roznia sie o najwyzej 0,015 p.p., inne ziarno) i ten sam Dirichlet (`artifacts/e003/zgodnosc_weighted.txt`). Przy ocenie pary: "szum" = przedzial 95% obejmuje 0.

**Komendy.**

```bash
artifacts/e003/eval.sh          # tokenizer-eval --per-doc-csv dla 21 tokenizerow (opcja add_special_tokens=False)
.venv/bin/python artifacts/e003/walidacja.py && .venv/bin/python artifacts/e003/walidacja2.py
.venv/bin/python artifacts/e003/analiza.py        # bootstrap, pary, regula 128k
.venv/bin/python artifacts/e003/weighted_klasy.py # oficjalne tokenizer-weighted per klasa i profil
.venv/bin/python artifacts/e003/bench2_odtworz.py && artifacts/e003/eval_bench2.sh
```

Wersje: tokenizers 0.23.3, Python 3.12.6, repo `tokenizer-pl-en-4b` z niezatwierdzonymi zmianami (drzewo robocze zawiera tez cudze, niezwiazane z E-003 zmiany, np. `gates.py`, `superbpe.py`).

## 2. Walidacja harnessu (przed rankingiem)

Warunek zlecenia: jesli zestawy te same, a liczby rozjezdzaja sie o wiecej niz 0,5%, STOP. **Zestawy sa te same i liczby sie zgadzaja.**

- Dokumenty i bajty: liczby dokumentow w `Ania/tok64k/bench/manifest.json` i w naszym `data/manifest.json` sa rowne dla wszystkich 7 zestawow (3000, 6000, 1500, 2000, 4000, 3000, 4000), a bajty w jej `arek-method/results_corpora.json` (wynik skryptow Arka uruchomionych przez Anie) sa rowne naszym co do bajta (np. kod 30 957 020). Jej `bench/manifest.json` podaje bajty o 2 na dokument wieksze (terminator `\x00\n`), z odchyleniem rzedu kilkuset bajtow na PDF-ach i matematyce (NFC i usuwanie `\x00`).
- B/tok dla v8 i dla `cleanl16` (to tokenizer `Ania/tok64k/tokenizer.json`: sha256 `a50a17c0...` rowny `tokenizer_sha256` w jej `code/out/cleanl16_manifest.json`), nasze `tokenizer-eval` vs jej wyniki:

| zestaw | dok. nasze/ich | bajty nasze/ich | tokenizer | B/tok nasze | B/tok ich | roznica % |
|---|---|---|---|---:|---:|---:|
| code_python | 4000/4000 | 30957020/30957020 | ania-64k (cleanl16) | 3.9089 | 3.9089 | +0.000 |
| code_python | 4000/4000 | 30957020/30957020 | slayer-v8 (arek_v8) | 3.9739 | 3.9739 | +0.001 |
| en_fineweb_edu | 4000/4000 | 17752351/17752351 | ania-64k (cleanl16) | 5.1207 | 5.1207 | +0.001 |
| en_fineweb_edu | 4000/4000 | 17752351/17752351 | slayer-v8 (arek_v8) | 5.1134 | 5.1134 | -0.001 |
| math_finemath | 3000/3000 | 14156274/14156274 | ania-64k (cleanl16) | 3.7760 | 3.7760 | +0.001 |
| math_finemath | 3000/3000 | 14156274/14156274 | slayer-v8 (arek_v8) | 3.8435 | 3.8435 | -0.001 |
| pl_dziennik_ustaw | 2000/2000 | 23420930/23420930 | ania-64k (cleanl16) | 3.9046 | 3.9046 | +0.001 |
| pl_dziennik_ustaw | 2000/2000 | 23420930/23420930 | slayer-v8 (arek_v8) | 4.1497 | 4.1497 | +0.001 |
| pl_finepdfs_edu | 3000/3000 | 36246478/36246478 | ania-64k (cleanl16) | 4.5795 | 4.5795 | +0.000 |
| pl_finepdfs_edu | 3000/3000 | 36246478/36246478 | slayer-v8 (arek_v8) | 4.4325 | 4.4325 | -0.000 |
| pl_fineweb2_late | 6000/6000 | 16323129/16323129 | ania-64k (cleanl16) | 4.9862 | 4.9862 | -0.000 |
| pl_fineweb2_late | 6000/6000 | 16323129/16323129 | slayer-v8 (arek_v8) | 4.7898 | 4.7898 | -0.001 |
| pl_wolne_lektury | 1500/1500 | 5784719/5784719 | ania-64k (cleanl16) | 4.1527 | 4.1527 | +0.001 |
| pl_wolne_lektury | 1500/1500 | 5784719/5784719 | slayer-v8 (arek_v8) | 3.9864 | 3.9864 | -0.001 |
max |roznica| %: 0.001

  Najwieksza roznica 0,001% (to zaokraglenie jej wynikow do 4 miejsc). Poprzednio (E-002) zgodnosc v8 z README v9d wyszla 0,01%.
- Kontrola na tokenizerach spoza Slayer: nasze B/tok vs jej `results/bench.json` (jej harness, te same pliki Arka):

| tokenizer (nasz / jej) | max |roznica| % | zestaw o najwiekszej roznicy | roznica % |
|---|---:|---|---:|
| lfm2 / lfm2 | 0.115 | code_python | -0.115 |
| llama31 / llama3 | 0.058 | code_python | +0.058 |
| qwen3 / qwen3 | 0.058 | code_python | +0.058 |
| gemma3 / gemma3 | 0.214 | code_python | -0.214 |
| nemo / mistral_nemo_tekken | 0.437 | code_python | -0.437 |
| bielik2 / bielik_11b_v3 | 0.044 | code_python | -0.044 |

  Roznice do 0,44% wystepuja wylacznie na `code_python`. Przyczyna ustalona: jej harness czyta pliki w trybie tekstowym i zamienia `\r\n` na `\n` (jej bajty kodu 30 934 474 = nasze 30 957 020 minus 22 546, a `\r\n` w naszym pliku jest dokladnie 22 546); na polskim, angielskim i matematyce roznice sa ponizej 0,1%. Nasz harness zgadza sie z harnessem Arka co do 0,001% (tam `\r` zostaje). Roznice nie zmieniaja zadnego rankingu (odstepy miedzy tokenizerami to 0,5-30%). Plik bielik2 (inny sha256 niz jej bielik_11b_v3, ten sam slownik w praktyce) zgadza sie z jej wynikiem do 0,044%.
- Odwracalnosc `decode(encode(x)) == x` (na 23 500 dok., `eval.json`): 100% dla 19 z 21 tokenizerow; bielik2 2 dokumenty niezgodne, qwen3 22 (normalizer NFC zmienia tekst), reszta bez bledu. Nie wplywa na B/tok.

## 3. Wyniki w klasach rozmiaru

Ranking tylko wewnatrz klas (porownanie slownika 32k z 200k nie ma sensu bez uwzglednienia kosztu warstwy wyjsciowej, o tym jest sekcja 4). Klasy: ~64k (v8, Ania 64K, nasze 64k, LFM2; 64 000 do 65 536), ~100-131k (nasze 100k i 128k, Ania 128K, DeepSeek-V3, Llama 3.1, Phi-4, OLMo 2, Nemo; 100 000 do 131 072), ~150-200k (Ania 160K i 200K, Qwen3, GLM-4.5, Llama 4, gpt-oss; 151 365 do 201 135), 262k (Gemma 3) i 32k (Bielik, nasze 32k) osobno. Status zbioru: "strojony" = zbior, na ktorym autor dobieral warianty; "ogladany" = zbior byl widziany, ale nie sluzyl do wyboru; "nieznany" = nie wiemy (dane treningowe nieujawnione, a to publiczne korpusy typu FineWeb, wiec nakladanie jest mozliwe i niesprawdzone). Uzasadnienie w sekcji 6.

#### Klasa ~64k

Wynik wazony (b) = B/tok z kosztu mieszanki, w nawiasie miejsce w klasie dla danego profilu wag.

| tokenizer | slownik | status zbioru | (b) rowne | (b) kod-mocny | (b) pl-mocny | (b) ania-vocab-cost |
|---|---:|---|---:|---:|---:|---:|
| slayer-v8 (Arek/Slayer/slayer-v8-64k) | 65536 | ogladany | 4.260 (1) | 4.272 (1) | 4.325 (2) | 4.429 (1) |
| ania-64k (Ania/tok64k/tokenizer.json) | 65536 | strojony | 4.233 (2) | 4.248 (2) | 4.326 (1) | 4.427 (2) |
| e001-64k (E-001) | 64000 | ogladany | 4.030 (3) | 4.125 (3) | 4.152 (3) | 4.218 (3) |
| lfm2 (LFM2) | 64400 | nieznany | 3.539 (4) | 3.519 (4) | 3.299 (4) | 3.498 (4) |

Roznica do lidera klasy, % (przedzial 95%, bootstrap sparowany po dokumentach, 2000 prob); lider danego profilu zaznaczony, "szum" = przedzial obejmuje 0.

| tokenizer | rowne | kod-mocny | pl-mocny | ania-vocab-cost |
|---|---:|---:|---:|---:|
| slayer-v8 | lider | lider | -0.02 [-0.25; +0.23] szum | lider |
| ania-64k | -0.63 [-0.83; -0.45] | -0.57 [-0.76; -0.40] | lider | -0.04 [-0.25; +0.15] szum |
| e001-64k | -5.41 [-5.50; -5.32] | -3.44 [-3.51; -3.36] | -4.02 [-4.26; -3.75] | -4.76 [-4.82; -4.69] |
| lfm2 | -16.92 [-17.04; -16.78] | -17.63 [-17.75; -17.51] | -23.72 [-23.99; -23.42] | -21.01 [-21.14; -20.88] |

Pary w klasie (wszystkie, 6 na profil) z przedzialem obejmujacym 0: ania-64k vs slayer-v8 (pl-mocny, +0.02 [-0.23; +0.25]); slayer-v8 vs ania-64k (ania-vocab-cost, +0.04 [-0.15; +0.25]). Pelna macierz: `artifacts/e003/analiza.json`, klucz `wszystkie_pary`.

Odpornosc na wybor wag (Dirichlet po grupach pl/en/kod/math, 10 000 losowan, alfa 1; identyczna dla wszystkich profili, bo wagi wewnatrz grup sa te same): pierwszy wg (b) = slayer-v8 84.5%, ania-64k 15.5%. Prog "odporny" to 95%.

#### Klasa ~100-131k

Wynik wazony (b) = B/tok z kosztu mieszanki, w nawiasie miejsce w klasie dla danego profilu wag.

| tokenizer | slownik | status zbioru | (b) rowne | (b) kod-mocny | (b) pl-mocny | (b) ania-vocab-cost |
|---|---:|---|---:|---:|---:|---:|
| ania-128k (Ania/tok64k/tokenizer-128k.json) | 131072 | strojony | 4.584 (1) | 4.596 (1) | 4.714 (1) | 4.827 (1) |
| e001-128k (E-001) | 128000 | ogladany | 4.227 (2) | 4.343 (2) | 4.406 (2) | 4.461 (2) |
| e001-100k (E-001) | 100000 | ogladany | 4.165 (3) | 4.273 (3) | 4.324 (3) | 4.383 (3) |
| deepseekv3 (DeepSeek-V3) | 128815 | nieznany | 3.755 (4) | 3.751 (4) | 3.512 (4) | 3.706 (4) |
| llama31 (Llama 3.1 (unsloth)) | 128256 | nieznany | 3.690 (5) | 3.743 (5) | 3.357 (6) | 3.580 (6) |
| phi4 (Phi-4) | 100352 | nieznany | 3.670 (6) | 3.724 (6) | 3.331 (7) | 3.557 (7) |
| olmo2 (OLMo 2) | 100278 | nieznany | 3.670 (7) | 3.724 (7) | 3.331 (8) | 3.557 (8) |
| nemo (Mistral Nemo (Tekken)) | 131072 | nieznany | 3.658 (8) | 3.707 (8) | 3.460 (5) | 3.645 (5) |

Roznica do lidera klasy, % (przedzial 95%, bootstrap sparowany po dokumentach, 2000 prob); lider danego profilu zaznaczony, "szum" = przedzial obejmuje 0.

| tokenizer | rowne | kod-mocny | pl-mocny | ania-vocab-cost |
|---|---:|---:|---:|---:|
| ania-128k | lider | lider | lider | lider |
| e001-128k | -7.77 [-7.99; -7.55] | -5.50 [-5.71; -5.27] | -6.53 [-6.79; -6.23] | -7.58 [-7.80; -7.33] |
| e001-100k | -9.14 [-9.36; -8.92] | -7.02 [-7.22; -6.79] | -8.28 [-8.54; -7.99] | -9.20 [-9.42; -8.95] |
| deepseekv3 | -18.08 [-18.34; -17.81] | -18.38 [-18.62; -18.14] | -25.50 [-25.79; -25.17] | -23.21 [-23.45; -22.93] |
| llama31 | -19.49 [-19.76; -19.21] | -18.56 [-18.79; -18.30] | -28.79 [-29.09; -28.46] | -25.82 [-26.07; -25.54] |
| phi4 | -19.94 [-20.19; -19.67] | -18.96 [-19.20; -18.71] | -29.33 [-29.62; -29.01] | -26.30 [-26.55; -26.02] |
| olmo2 | -19.94 [-20.19; -19.67] | -18.96 [-19.20; -18.71] | -29.33 [-29.62; -29.01] | -26.30 [-26.55; -26.02] |
| nemo | -20.19 [-20.37; -19.97] | -19.34 [-19.49; -19.18] | -26.60 [-26.79; -26.40] | -24.47 [-24.63; -24.30] |

Pary w klasie (wszystkie, 28 na profil) z przedzialem obejmujacym 0: phi4 vs olmo2 (rowne, +0.00 [+0.00; +0.00]); phi4 vs olmo2 (kod-mocny, +0.00 [+0.00; +0.00]); phi4 vs olmo2 (pl-mocny, +0.00 [+0.00; +0.00]); phi4 vs olmo2 (ania-vocab-cost, +0.00 [+0.00; +0.00]). Pelna macierz: `artifacts/e003/analiza.json`, klucz `wszystkie_pary`.

Odpornosc na wybor wag (Dirichlet po grupach pl/en/kod/math, 10 000 losowan, alfa 1; identyczna dla wszystkich profili, bo wagi wewnatrz grup sa te same): pierwszy wg (b) = ania-128k 100.0%, llama31 0.0%. Prog "odporny" to 95%.

#### Klasa ~150-200k

Wynik wazony (b) = B/tok z kosztu mieszanki, w nawiasie miejsce w klasie dla danego profilu wag.

| tokenizer | slownik | status zbioru | (b) rowne | (b) kod-mocny | (b) pl-mocny | (b) ania-vocab-cost |
|---|---:|---|---:|---:|---:|---:|
| ania-200k (Ania/tok64k/tokenizer-200k.json) | 200704 | strojony | 4.777 (1) | 4.791 (1) | 4.932 (1) | 5.051 (1) |
| ania-160k (Ania/tok64k/tokenizer-160k.json) | 163840 | strojony | 4.688 (2) | 4.701 (2) | 4.832 (2) | 4.947 (2) |
| llama4 (Llama 4) | 201135 | nieznany | 4.030 (3) | 4.091 (3) | 3.910 (3) | 4.059 (3) |
| gptoss (gpt-oss) | 200019 | nieznany | 3.848 (4) | 3.914 (4) | 3.621 (4) | 3.815 (4) |
| glm45 (GLM-4.5) | 151365 | nieznany | 3.786 (5) | 3.859 (5) | 3.533 (5) | 3.733 (5) |
| qwen3 (Qwen3) | 151669 | nieznany | 3.641 (6) | 3.722 (6) | 3.365 (6) | 3.576 (6) |

Roznica do lidera klasy, % (przedzial 95%, bootstrap sparowany po dokumentach, 2000 prob); lider danego profilu zaznaczony, "szum" = przedzial obejmuje 0.

| tokenizer | rowne | kod-mocny | pl-mocny | ania-vocab-cost |
|---|---:|---:|---:|---:|
| ania-200k | lider | lider | lider | lider |
| ania-160k | -1.86 [-1.88; -1.84] | -1.87 [-1.89; -1.85] | -2.04 [-2.06; -2.02] | -2.04 [-2.06; -2.03] |
| llama4 | -15.64 [-15.91; -15.35] | -14.60 [-14.83; -14.35] | -20.73 [-21.02; -20.41] | -19.64 [-19.89; -19.37] |
| gptoss | -19.45 [-19.72; -19.16] | -18.30 [-18.53; -18.04] | -26.58 [-26.88; -26.25] | -24.46 [-24.72; -24.18] |
| glm45 | -20.76 [-21.01; -20.49] | -19.45 [-19.66; -19.22] | -28.37 [-28.64; -28.09] | -26.08 [-26.31; -25.83] |
| qwen3 | -23.79 [-23.99; -23.56] | -22.30 [-22.46; -22.13] | -31.77 [-31.98; -31.55] | -29.20 [-29.38; -29.01] |

Pary w klasie (wszystkie, 15 na profil) z przedzialem obejmujacym 0: brak. Pelna macierz: `artifacts/e003/analiza.json`, klucz `wszystkie_pary`.

Odpornosc na wybor wag (Dirichlet po grupach pl/en/kod/math, 10 000 losowan, alfa 1; identyczna dla wszystkich profili, bo wagi wewnatrz grup sa te same): pierwszy wg (b) = ania-200k 100.0%. Prog "odporny" to 95%.

#### Klasa 262k

Wynik wazony (b) = B/tok z kosztu mieszanki, w nawiasie miejsce w klasie dla danego profilu wag.

| tokenizer | slownik | status zbioru | (b) rowne | (b) kod-mocny | (b) pl-mocny | (b) ania-vocab-cost |
|---|---:|---|---:|---:|---:|---:|
| gemma3 (Gemma 3 (unsloth)) | 262145 | nieznany | 3.582 (1) | 3.560 (1) | 3.465 (1) | 3.634 (1) |

Jedyny tokenizer w klasie, bez porownania wewnatrz klasy.

#### Klasa 32k

Wynik wazony (b) = B/tok z kosztu mieszanki, w nawiasie miejsce w klasie dla danego profilu wag.

| tokenizer | slownik | status zbioru | (b) rowne | (b) kod-mocny | (b) pl-mocny | (b) ania-vocab-cost |
|---|---:|---|---:|---:|---:|---:|
| e001-32k (E-001) | 32000 | ogladany | 3.765 (1) | 3.842 (1) | 3.832 (1) | 3.907 (1) |
| bielik2 (Bielik (v2/v3, 32k)) | 32128 | nieznany | 3.082 (2) | 3.048 (2) | 2.835 (2) | 3.025 (2) |

Roznica do lidera klasy, % (przedzial 95%, bootstrap sparowany po dokumentach, 2000 prob); lider danego profilu zaznaczony, "szum" = przedzial obejmuje 0.

| tokenizer | rowne | kod-mocny | pl-mocny | ania-vocab-cost |
|---|---:|---:|---:|---:|
| e001-32k | lider | lider | lider | lider |
| bielik2 | -18.15 [-18.32; -17.96] | -20.67 [-20.79; -20.54] | -26.00 [-26.11; -25.87] | -22.57 [-22.67; -22.46] |

Pary w klasie (wszystkie, 1 na profil) z przedzialem obejmujacym 0: brak. Pelna macierz: `artifacts/e003/analiza.json`, klucz `wszystkie_pary`.

Odpornosc na wybor wag (Dirichlet po grupach pl/en/kod/math, 10 000 losowan, alfa 1; identyczna dla wszystkich profili, bo wagi wewnatrz grup sa te same): pierwszy wg (b) = e001-32k 100.0%. Prog "odporny" to 95%.

### Per zestaw (B/tok, bez wag)

| tokenizer | kod py | EN web | math | PL ustawy | PL pdf | PL web | PL lektury |
|---|---:|---:|---:|---:|---:|---:|---:|
| slayer-v8 | 3.974 | 5.113 | 3.843 | 4.150 | 4.432 | 4.790 | 3.986 |
| ania-64k | 3.909 | 5.121 | 3.776 | 3.905 | 4.580 | 4.986 | 4.153 |
| e001-64k | 3.942 | 4.622 | 3.495 | 4.081 | 4.397 | 4.657 | 3.864 |
| lfm2 | 3.618 | 4.695 | 3.473 | 2.758 | 2.902 | 2.957 | 2.733 |
| ania-128k | 4.165 | 5.641 | 4.042 | 4.201 | 5.081 | 5.605 | 4.584 |
| e001-128k | 4.109 | 4.826 | 3.605 | 4.343 | 4.785 | 5.107 | 4.207 |
| e001-100k | 4.056 | 4.763 | 3.572 | 4.264 | 4.656 | 4.955 | 4.084 |
| deepseekv3 | 3.908 | 4.811 | 3.677 | 2.902 | 3.145 | 3.181 | 2.928 |
| llama31 | 4.250 | 4.786 | 3.610 | 2.631 | 2.817 | 2.885 | 2.710 |
| phi4 | 4.246 | 4.783 | 3.590 | 2.603 | 2.784 | 2.852 | 2.680 |
| olmo2 | 4.246 | 4.783 | 3.590 | 2.603 | 2.784 | 2.852 | 2.680 |
| nemo | 3.906 | 4.660 | 3.433 | 2.770 | 3.144 | 3.222 | 2.968 |
| ania-200k | 4.308 | 5.930 | 4.182 | 4.354 | 5.370 | 5.968 | 4.853 |
| ania-160k | 4.242 | 5.797 | 4.118 | 4.284 | 5.234 | 5.798 | 4.731 |
| llama4 | 4.204 | 4.819 | 3.743 | 3.525 | 3.674 | 3.811 | 3.316 |
| gptoss | 4.215 | 4.834 | 3.626 | 2.970 | 3.211 | 3.333 | 3.032 |
| glm45 | 4.239 | 4.779 | 3.582 | 2.844 | 3.085 | 3.198 | 2.937 |
| qwen3 | 4.172 | 4.693 | 3.439 | 2.582 | 2.895 | 3.000 | 2.825 |
| gemma3 | 3.438 | 4.705 | 3.369 | 2.792 | 3.319 | 3.499 | 3.115 |
| e001-32k | 3.720 | 4.332 | 3.324 | 3.706 | 3.960 | 4.160 | 3.509 |
| bielik2 | 3.151 | 4.215 | 3.077 | 2.216 | 2.460 | 2.531 | 2.374 |

### Co z tego wynika w klasach

- **~64k: nierozstrzygniete, to nie jest wygrana v8.** Lider zalezy od profilu wag: slayer-v8 jest pierwszy w `rowne`, `kod-mocny` i `ania-vocab-cost`, Ania 64K w `pl-mocny`; roznica v8 nad Ania to 0,6% w `rowne` i `kod-mocny` (przedzialy nie obejmuja 0, ale zbior jest dla Ani "strojony"), a w `pl-mocny` i `ania-vocab-cost` przedzial obejmuje 0 (szum). Dirichlet: v8 pierwszy w 84,5% losowan, ponizej progu 95%, wiec o miejscu 1-2 decyduje wybor wag. Wedlug zestawow: v8 wygrywa na kodzie, matematyce i Dzienniku Ustaw (wg README Ani przyczyna to cyfry ciete pojedynczo; nie sprawdzalismy), Ania na PDF-ach, polskim webie i lekturach; EN praktycznie rowne (5,121 vs 5,113). oba przewyzszaja nasze zwykle BPE 64k o 3-6% w (b) i LFM2 o 20-31%; roznica to przepis (superwordy, osobne nowe linie, dane), nie rozmiar slownika. Na zestawie niewidzianym (sekcja 5, tylko PL i EN) Ania 64K jest lepsza od v8 na wszystkich czterech plikach.
- **~100-131k:** Ania 128K pierwsza w kazdym profilu i w 99,97% losowan Dirichleta; nasze 128k drugie (5,5-7,8% ponizej Ani, przedzialy waskie), nasze 100k trzecie (nasze 128k jest od niego lepsze o 1,5-1,9%); znane modele 18-29% ponizej Ani. Kolejnosc DeepSeek, Llama, Phi/OLMo, Nemo zmienia sie z profilem (Nemo przeskakuje na 5. miejsce w `pl-mocny` i `ania-vocab-cost`, bo jest lepszy na polskim niz Llama i OLMo). Phi-4 i OLMo 2 to ten sam wynik, nie szum miedzy roznymi tokenizerami.
- **~150-200k:** Ania 200K pierwsza (100% Dirichlet), 160K ok. 1,9-2,0% nizej, potem Llama 4 (14,6-20,7% ponizej lidera), gpt-oss, GLM-4.5, Qwen3. Wszystkie pary rozne (zaden przedzial nie obejmuje 0).
- **262k:** Gemma 3 sama, bez porownania w klasie.
- **32k:** nasze 32k lepsze od Bielika o 22-35% w (b) (Bielik ma 2,2-2,6 B/tok na polskim); porownanie przepisow o tym samym rozmiarze slownika.

## 4. Regula oplacalnosci 128k z `PROGI.md`

Regula (zamrozona 2026-12-07, nie zmieniana): 128k splaca sie, gdy wazony wynik tokeny/bajt poprawia sie o wiecej niz X% na podwojenie slownika; X to udzial warstwy wyjsciowej: 3,9% (d_model 2560), 4,7% (3072), 6,2% (4096). Wynik w przedziale X to "nie rozstrzygniete". Przyrost = (b) 128k / (b) 64k - 1 (oba przejscia to dokladnie podwojenie: 64 000 -> 128 000 i 65 536 -> 131 072), przedzial z bootstrapu sparowanego (2000 prob). Werdykt per d_model: "oplaca sie" gdy dolna granica przedzialu jest nad X, "nie oplaca sie" gdy gorna pod X, w pozostalych przypadkach "nie rozstrzygniete".

| rodzina | profil wag | przyrost (b) 64k->128k, % [95%] | d_model 2560 (X=3,9%) | d_model 3072 (X=4,7%) | d_model 4096 (X=6,2%) | werdykt ogolny |
|---|---|---:|---|---|---|---|
| Ania 64K -> 128K (65 536 -> 131 072, superwordy) | rowne | +8.28 [+8.22; +8.34] | oplaca sie | oplaca sie | oplaca sie | powyzej calego zakresu X |
| Ania 64K -> 128K (65 536 -> 131 072, superwordy) | kod-mocny | +8.19 [+8.13; +8.25] | oplaca sie | oplaca sie | oplaca sie | powyzej calego zakresu X |
| Ania 64K -> 128K (65 536 -> 131 072, superwordy) | pl-mocny | +8.98 [+8.91; +9.04] | oplaca sie | oplaca sie | oplaca sie | powyzej calego zakresu X |
| Ania 64K -> 128K (65 536 -> 131 072, superwordy) | ania-vocab-cost | +9.03 [+8.97; +9.08] | oplaca sie | oplaca sie | oplaca sie | powyzej calego zakresu X |
| nasze E-001 64k -> 128k (zwykle BPE) | rowne | +4.91 [+4.86; +4.96] | oplaca sie | oplaca sie | nie oplaca sie | nie rozstrzygniete (zalezy od d_model) |
| nasze E-001 64k -> 128k (zwykle BPE) | kod-mocny | +5.28 [+5.24; +5.33] | oplaca sie | oplaca sie | nie oplaca sie | nie rozstrzygniete (zalezy od d_model) |
| nasze E-001 64k -> 128k (zwykle BPE) | pl-mocny | +6.13 [+6.09; +6.17] | oplaca sie | oplaca sie | nie oplaca sie | nie rozstrzygniete (zalezy od d_model) |
| nasze E-001 64k -> 128k (zwykle BPE) | ania-vocab-cost | +5.75 [+5.71; +5.79] | oplaca sie | oplaca sie | nie oplaca sie | nie rozstrzygniete (zalezy od d_model) |

**Werdykt wg zamrozonej reguly.**

- **Rodzina Ani 64K -> 128K: powyzej calego zakresu X we wszystkich czterech profilach** (przyrost +8,2 do +9,0%, dolna granica przedzialu 8,13% przekracza gorny kraniec zakresu 6,2%). 128k oplaca sie kosztowo przy kazdym d_model z zakresu 2560-4096. Uwagi: (1) jej baza to 65 536, wiec X liczone dla niej jest o ok. 2,4% wyzsze (okolo 4,0 / 4,8 / 6,4%), co nie zmienia werdyktu; (2) 128K to ten sam przepis (`cleanl128`: ta sama mieszanka, ten sam korpus 2,5 GB, superwordy podwojone z 16 384 do 32 768, sha256 pliku zgodny z `tokenizer_sha256` w manifescie); (3) zbior jest dla niej "strojony", ale na niewidzianym bench2 przyrost jest podobny lub wiekszy (sekcja 5, tylko PL i EN).
- **Nasze E-001 64k -> 128k: nierozstrzygniete w ogolnosci.** Przyrost +4,9 do +6,1%; wzgledem d_model: **2560 oplaca sie, 3072 oplaca sie (dolna granica 4,86% nad 4,7%, zapas niewielki), 4096 nie oplaca sie** (gorna granica 4,96 do 6,17% pod 6,2%; w `pl-mocny` margines to tylko 0,03 p.p.). Prawdziwego d_model modelu 4.2B nadal nie znamy, wiec wlasciwy werdykt to zakres.
- Roznica 8,2-9,0% (Ania) vs 4,9-6,1% (nasze) nie jest przypisywalna samym superwordom: rodzina Ani ma tez 8-krotnie wiekszy korpus, osobne nowe linie i inne dane. Wg zestawow Ania zyskuje na EN +10,2%, kodzie +6,6%, matematyce +7,0%, a my na EN +4,4%, kodzie +4,2%, matematyce +3,1% (tabela nizej). Zeby rozdzielic efekt superwordow od korpusu, trzeba trenowac nasz wariant na tym samym korpusie (nie zrobione).

Per zestaw (przyrost B/tok 64k -> 128k, bez wag; przedzial 95%):

| zestaw | Ania 64K->128K, % [95%] | nasze 64k->128k, % [95%] |
|---|---:|---:|
| code_python | +6.55 [+6.46; +6.64] | +4.22 [+4.13; +4.31] |
| en_fineweb_edu | +10.15 [+10.06; +10.25] | +4.41 [+4.33; +4.48] |
| math_finemath | +7.03 [+6.87; +7.19] | +3.15 [+3.00; +3.31] |
| pl_dziennik_ustaw | +7.59 [+7.29; +7.89] | +6.44 [+6.27; +6.60] |
| pl_finepdfs_edu | +10.95 [+10.83; +11.08] | +8.81 [+8.72; +8.90] |
| pl_fineweb2_late | +12.42 [+12.33; +12.50] | +9.67 [+9.59; +9.75] |
| pl_wolne_lektury | +10.38 [+10.20; +10.55] | +8.87 [+8.73; +9.00] |

Regula mowi o koszcie obliczen warstwy wyjsciowej wzgledem kompresji; nie mowi o jakosci modelu (o tym rozstrzyga A/B na modelach).

## 5. Zestaw niewidziany: bench2 Ani (odtworzone 4 z 9 zestawow)

Odtworzone wlasnym kodem wg `Ania/tok64k/bench2/manifest.json` (nie uruchomiono jej skryptow): `pl_flores_dev`, `en_flores_dev`, `pl_web_b`, `en_edu_b`. **Sha256 wszystkich czterech plikow (z terminatorem `\x00\n`, NFC) zgodny z jej manifestem, takze liczby dokumentow i bajtow: status "odtworzony".** Dane tylko w `data/raw/bench2/` (katalog `data/raw/` jest w `.gitignore`, sprawdzone `git check-ignore`; dane nie sa commitowane). Licencje zrodel: FineWeb-2 i FineWeb-Edu ODC-By, FLORES+ CC BY-SA 4.0 (oficjalny `openlanguagedata/flores_plus` jest bramkowany, uzyto niebramkowanego lustra `israel/flores_plus`, tak jak w jej manifescie).

Pominiete: `pl_wiki_b` (zrodla niebramkowane, ale ok. 2 GB pobrania i listy wykluczen, pominiete z braku czasu), `agent_b` i `agent_b_calls` (APIGen-MT-5k nie jest bramkowany, ale ma licencje CC BY-NC 4.0, a jej render do formatu Hermes/Qwen jest w manifescie opisany jedna linijka, wiec odtworzenie wymagaloby zgadywania z jej kodu; nasze zestawy nie maja domeny agent), `code_b` (klonowanie repozytoriow GitHub, poza zakresem zlecenia), `mcp_b` (uruchamianie cudzych pakietow npx/uvx, poza zakresem zlecenia). Status wzgledem tych zestawow: Ania "niewidziany przy wyborze wariantu" (wg docstringu jej `bench2_fetch.py`), nasze E-001 "niewidziany" (zrodla treningu to inne pliki: FineWeb-2 `000_00000` i FineWeb-Edu `000_00000`, wobec `001_00007` i `013_00005` w bench2; nakladanie dokumentow miedzy plikami niesprawdzane), v8 i znane modele "nieznany".

Kontrola odtworzenia: nasze B/tok dla v8, cleanl16 (Ania 64K), Llama 3, Qwen3 i Nemo zgadzaja sie z jej `results/bench2.json` do 0,00% na wszystkich czterech zestawach (`artifacts/e003/bench2_porownanie.md`).

B/tok (bez wag, bez kodu i matematyki; to nie jest benchmark wazony):

| tokenizer | pl_flores_dev | en_flores_dev | pl_web_b | en_edu_b |
|---|---:|---:|---:|---:|
| slayer-v8 (~64k) | 5.014 | 5.228 | 4.894 | 5.271 |
| ania-64k (~64k) | 5.450 | 5.355 | 5.106 | 5.296 |
| e001-64k (~64k) | 4.952 | 4.705 | 4.751 | 4.719 |
| lfm2 (~64k) | 3.080 | 4.796 | 2.974 | 4.785 |
| ania-128k (~100-131k) | 6.186 | 5.938 | 5.752 | 5.840 |
| e001-128k (~100-131k) | 5.446 | 4.912 | 5.211 | 4.919 |
| e001-100k (~100-131k) | 5.285 | 4.849 | 5.057 | 4.859 |
| deepseekv3 (~100-131k) | 3.293 | 4.913 | 3.212 | 4.904 |
| llama31 (~100-131k) | 2.928 | 4.892 | 2.902 | 4.882 |
| phi4 (~100-131k) | 2.892 | 4.890 | 2.870 | 4.878 |
| olmo2 (~100-131k) | 2.892 | 4.890 | 2.870 | 4.878 |
| nemo (~100-131k) | 3.420 | 4.770 | 3.251 | 4.759 |
| ania-200k (~150-200k) | 6.636 | 6.242 | 6.130 | 6.141 |
| ania-160k (~150-200k) | 6.421 | 6.100 | 5.953 | 6.002 |
| llama4 (~150-200k) | 3.994 | 4.909 | 3.863 | 4.916 |
| gptoss (~150-200k) | 3.414 | 4.942 | 3.365 | 4.930 |
| glm45 (~150-200k) | 3.276 | 4.887 | 3.229 | 4.876 |
| qwen3 (~150-200k) | 3.081 | 4.806 | 3.026 | 4.801 |
| gemma3 (262k) | 3.681 | 4.876 | 3.535 | 4.801 |
| e001-32k (32k) | 4.396 | 4.397 | 4.232 | 4.434 |
| bielik2 (32k) | 2.629 | 4.422 | 2.543 | 4.314 |

Wybrane pary, roznica B/tok w % [95%, bootstrap sparowany po dokumentach]:

| para (A vs B) | pl_flores_dev | en_flores_dev | pl_web_b | en_edu_b |
|---|---:|---:|---:|---:|
| ania-64k vs slayer-v8 | +8.69 [+8.06; +9.23] | +2.44 [+1.83; +3.06] | +4.31 [+4.04; +4.56] | +0.48 [+0.15; +0.81] |
| ania-64k vs e001-64k | +10.05 [+9.28; +10.82] | +13.81 [+12.78; +14.88] | +7.46 [+7.12; +7.77] | +12.23 [+11.51; +12.93] |
| slayer-v8 vs e001-64k | +1.25 [+0.77; +1.73] | +11.10 [+10.39; +11.78] | +3.01 [+2.87; +3.15] | +11.69 [+11.22; +12.15] |
| ania-128k vs ania-64k | +13.51 [+12.97; +13.97] | +10.89 [+10.38; +11.36] | +12.66 [+12.53; +12.78] | +10.27 [+10.01; +10.53] |
| e001-128k vs e001-64k | +9.98 [+9.54; +10.39] | +4.39 [+4.03; +4.80] | +9.67 [+9.56; +9.79] | +4.24 [+4.03; +4.45] |
| ania-128k vs e001-128k | +13.59 [+12.61; +14.52] | +20.89 [+19.63; +22.20] | +10.38 [+9.98; +10.75] | +18.72 [+17.85; +19.55] |
| ania-200k vs ania-128k | +7.28 [+6.88; +7.69] | +5.11 [+4.78; +5.47] | +6.57 [+6.49; +6.65] | +5.15 [+4.99; +5.31] |

Wnioski z bench2 (tylko PL i EN): Ania 64K jest lepsza od v8 na wszystkich czterech plikach (od +0,5% na EN edu do +8,7% na FLORES PL), czyli kierunek z sekcji 3 (v8 o 0,6% lepszy w `rowne` i `kod-mocny`) odwraca sie na niewidzianym polskim; przewaga v8 w sekcji 3 pochodzi z kodu, matematyki i Dziennika Ustaw, ktorych bench2 nie ma. Przyrost 64k -> 128k: Ania +10,3 do +13,5%, nasze +4,2 do +10,0% (polski blisko +10%, angielski ok. +4,3%), zgodnie z sekcja 4; regula nie jest tu stosowana (brak kodu, matematyki i wag).

## 6. Status zbiorow (per komorka)

| tokenizer | zestawy testowe sekcji 3 (7 zestawow, `data/raw/test`) | bench2 (4 odtworzone zestawy) |
|---|---|---|
| Ania 64K/128K/160K/200K | **strojony**: te same dokumenty co w jej `bench/` (liczby dokumentow rowne, bajty rowne co do terminatorow), a docstring jej `code/bench2_fetch.py` mowi wprost: "candidate selection was tuned on bench/" | niewidziany przy wyborze (wg autorki), zbior odtworzony |
| Slayer v8 | **ogladany**: zbior odlozony Arka; jego README: "Pliki testowe nie byly czytane przy budowie"; nie sprawdzono, czy wybieral na nim warianty | nieznany |
| nasze E-001 32k/64k/100k/128k | **ogladany** (te same testy do oceny, nie do wyboru; rozlacznosc z treningiem udowodniona w manifescie) | niewidziany (inne pliki niz trening) |
| znane modele (qwen3, deepseekv3, llama31, llama4, gemma3, nemo, glm45, phi4, bielik2, olmo2, lfm2, gptoss) | **nieznany**: dane treningowe nieujawnione, zestawy to publiczne korpusy (FineWeb itd.), nakladanie mozliwe | nieznany |

Skutek: porownania z udzialem rodziny Ani w sekcji 3 sa skrzywione na jej korzysc (zestaw strojony); stad kontrola na bench2.

## 7. Ograniczenia

- Brak domeny agent (profil Ani ma ja pominieta, 10% wagi); tokenizery Slayer i Ani zyskuja na agencie, czego tu nie mierzymy. Kod to tylko Python; matematyka to FineMath. Wagi to przyklady, nie decyzja zespolu.
- Dla rodziny Ani zbior jest "strojony"; bench2 jest niewidziany, ale ma tylko PL i EN (4 z 9 zestawow), wiec nie rozstrzyga o kodzie i matematyce.
- Nasze E-001 to pilot 300 MB, jedno ziarno, zwykle BPE; rodzina Ani trenowana na 2,5 GB z superwordami, osobnymi nowymi liniami i danymi agentowymi. Porownanie Ania vs nasze to porownanie przepisow i korpusow, nie rozmiaru slownika.
- Przedzialy bootstrapu (waskie, okolo +-0,1 p.p. dla duzych zbiorow) obejmuja tylko losowanie dokumentow testowych, nie zmiennosc treningu ani wybor wag; Dirichlet pokazuje wybor wag osobno.
- Znane modele: pliki tokenizerow bez znanych rewizji (sha256 zgodne z plikami autorki dla 5 z 6 sprawdzonych); B/tok na polskim ocenia kompresje tych slownikow, nie jakosc modeli. Bielik v2/v3 maja wspolny slownik 32k; uzyto pliku bielik2.
- Roznice w kodzie Python miedzy naszym harnessem a harnessem Ani do 0,44% to obsluga `\r\n` (sekcja 2); nasze wyniki sa zgodne z harnessem Arka.
- B/tok nie mowi nic o jakosci modelu; regula z `PROGI.md` to argument kosztowy.
- Odwracalnosc: qwen3 (22 dok.) i bielik2 (2 dok.) nie sa odwracalne na naszych dokumentach; nie wplywa na B/tok.

## 8. Wniosek

1. Walidacja harnessu przeszla: na tych samych dokumentach nasze liczby zgadzaja sie z wynikami skryptow Arka (v8, cleanl16) do 0,001%; ranking mozna czytac.
2. W klasie ~64k miejsca 1-2 (v8 vs Ania 64K) sa **nierozstrzygniete**: zaleza od profilu wag (84,5% Dirichlet), roznica to najwyzej 0,6%, a zbior jest dla Ani strojony; na niewidzianym polskim wygrywa Ania. Oba przewyzszaja nasze zwykle BPE 64k o 3-5%.
3. W klasach ~100-131k i ~150-200k pierwsza jest rodzina Ani (w kazdym profilu, 99,97-100% losowan wag); nasze 128k jest drugie o 5,5-7,8% nizej, znane modele daleko dalej. Tu uwaga o zbiorze strojonym dotyczy wprost lidera, a bench2 potwierdza przewage na PL i EN, nie na kodzie.
4. Regula 128k: **Ania 64K -> 128K oplaca sie przy kazdym d_model z zakresu** (+8,2 do +9,0%, powyzej 6,2%); **nasze 64k -> 128k jest nierozstrzygniete**: oplaca sie przy d_model 2560 i 3072, nie oplaca sie przy 4096. Do rozstrzygniecia potrzebne: prawdziwe d_model, wiekszy korpus i ziarna dla naszych tokenizerow, trening na tym samym korpusie co Ania (zeby oddzielic superwordy od danych), domena agent.

## 9. Sha256 tokenizerow

| etykieta | slownik | sha256 pliku tokenizer.json |
|---|---:|---|
| ania-128k | 131072 | `a1fb6e5e4e39e33571ebe1bffa8433b065bc36d7b4123acf4cb5b8807bfecb8f` |
| ania-160k | 163840 | `7328c6e6ce68026a79dd20c28a1efc4f0fbb1382223827748a254ed68de336a1` |
| ania-200k | 200704 | `73a47ee1e44b99a999fc14aa58b1608ad7e238fdd1af367b1017b15f7feecc77` |
| ania-64k | 65536 | `a50a17c01607c8e2a45a23164b61efdbef271f0c045381762a5a06415899b77c` |
| bielik2 | 32128 | `12d8d9f5d3124492bdef7ba8ac3e8f8e713d39518741d049322cc0b174041170` |
| deepseekv3 | 128815 | `621ac2e32d0dba658404412318818aaa8ce8cda492e59830109d8da6b517fb41` |
| e001-100k | 100000 | `0c91af7ea19cd6c8b953ee92e5144d3229ac7969f899816194c0286798101f57` |
| e001-128k | 128000 | `2062a500620fc04be37ba08551822a3e70a98a7f4d686c4461fb0f02da2392ce` |
| e001-32k | 32000 | `8b21a07d612eccbe882dcdbcee58d03d4b6f54ccb4b0512a87799bfa13c075df` |
| e001-64k | 64000 | `638d7b986a9223e4dc7d3df16c1dd939bbedd06f5d617f2f85ca628b5bcd1df0` |
| gemma3 | 262145 | `4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795` |
| glm45 | 151365 | `9340665016419c825c4bdabbcc9acc43b7ca2c68ce142724afa829abb1be5efd` |
| gptoss | 200019 | `0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3` |
| lfm2 | 64400 | `98cff83b4f6d7e9d8929bebc62b07e92cf1b3f99c80d16bafe8b84a75448f40b` |
| llama31 | 128256 | `6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b` |
| llama4 | 201135 | `172c9eb4beafc72601690da3ccfcede5c2e6806a8d5ec1fca33e22acea8023a4` |
| nemo | 131072 | `e11c71726323d33da7b8d6f6f269f1988931c0a52b7122bcdd8c05042974e0db` |
| olmo2 | 100278 | `73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca` |
| phi4 | 100352 | `9f38d05d9d25756bb2f181ab5a0cebcd59e638df10336fc7ed1010f7296d0298` |
| qwen3 | 151669 | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| slayer-v8 | 65536 | `42fd68001620360a229ab58b06ec2036b67ade70b7becacb64643122e3d67ec0` |
