# Dziennik eksperymentow

Zasada: kazdy eksperyment ma wpis z piecioma polami. Wpis dodajemy PRZED uruchomieniem
(konfiguracja, hipoteza), a wynik, ograniczenia i wniosek uzupelniamy PO. Nie edytujemy
starych wpisow; poprawki dopisujemy jako nowe ("Korekta do E-001").

## Szablon wpisu

```markdown
## E-NNN: krotki tytul

- **Data:** RRRR-MM-DD
- **Hipoteza i progi:** (co sprawdzamy, odniesienie do PROGI.md i jego commita)
- **Konfiguracja:**
  - dane treningowe: (manifest, commit, sha256)
  - zestawy testowe: (nazwa, wersja, sha256; potwierdzenie, ze nie ma ich w treningu)
  - tokenizer: (vocab-size, pretokenizer, tokeny specjalne, min-frequency)
  - komenda: (dokladna komenda `uv run ...`)
  - wersje: (tokenizers, python, commit repo)
- **Wynik:** (tabela z `evaluate`, plik JSON w artifacts/)
- **Ograniczenia:** (wielkosc probki, co nie zostalo zmierzone, czynniki zaklocajace)
- **Wniosek:** (tylko to, na co pozwala wynik; co dalej)
```

## Wpisy

## E-000: wzorzec cl100k w HF tokenizers po cichu nie grupuje cyfr po 3

- **Data:** 2026-12-06
- **Hipoteza i progi:** pretokenizer HF tokenizers (Oniguruma) tnie tak samo jak `regex`/tiktoken dla wzorcow z tiktoken. Nie dotyczy progow z PROGI.md.
- **Konfiguracja:** tiktoken 0.14.0, tokenizers 0.23.3; wzorzec `cl100k_base` z `tiktoken.get_encoding(...)._pat_str`; test `tests/test_pretokenizer_equivalence.py` (polski NFC i NFD, skroty angielskie, liczby, kod, puste linie, koncowe spacje); komenda `uv run pytest -q`.
- **Wynik:** gpt2, o200k, llama3, custom-pl zgodne. cl100k wklejony bez zmian: "1234567" i "2026" zostaja jednym kawalkiem zamiast `123|456|7` i `202|6`. Przyczyna: `\p{N}{1,3}+` w Oniguruma nie jest zaborcze. Po zamianie `X{m,n}+` na `(?>X{m,n})` (`translate_possessive`) wynik jest zgodny z tiktoken. Wariant bez tlumaczenia zostal jako `cl100k-raw`, tylko do demonstracji.
- **Ograniczenia:** porownanie na malej probce, nie na duzym korpusie; sprawdzono tylko kwantyfikatory ograniczone z plusem, inne roznice silnikow moga istniec; nie sprawdzalismy, jak zachowuje sie rustbpe.
- **Wniosek:** wzorca z tiktoken nie wolno wklejac do HF tokenizers bez tlumaczenia i testu rownowaznosci. Config.json zapisuje wzorzec zrodlowy i przetlumaczony.

## E-001: jak rosnie B/tok z rozmiarem slownika (32k, 64k, 100k, 128k)

- **Data:** 2026-12-07
- **Hipoteza i progi:** B/tok (bajty UTF-8 na token) rosnie z V wolniej niz prog zwrotu. Z `docs/rodzina-modeli.md` i `PROGI.md`: dla modelu 4.2B (d_model 3072, embeddingi tied) 128k zwraca sie dopiero, gdy B/tok rosnie o wiecej niz ok. 4,7% na podwojenie slownika. Regula decyzji w `PROGI.md` (commit 37cbe39, zamrozona 2026-12-07 11:03:57) podaje prog X jako zakres 3,9-6,2% (d_model 2560-4096; prawdziwe d_model nieznane), a wynik w zakresie X to "nie rozstrzygniete", nie "tak". 4,7% to tylko punkt zakresu (d_model 3072), nie prog.
- **Konfiguracja:**
  - dane treningowe: `data/manifest.json` (6 zrodel, ok. 300 MB, PL 35% / EN 33% / kod 25% / math 7% bajtowo; rewizje zbiorow to pelne commity; sha256 plikow zrodlowych z metadanych LFS Hub, sha256 wynikow lokalnie); pliki w `data/raw/train/*.txt` (poza gitem); dokumenty jeden po drugim, kazdy konczy sie znakiem nowej linii (wewnatrz dokumentu linie zostaja, trener HF czyta plik linia po linii).
  - zestawy testowe: te same 7 zrodel, pliki i liczby dokumentow co w publicznym harnessie slayerlabs (`tokbench.py`), odtworzone wlasnym kodem (`src/tokenizer_lab/fetch_data.py`); wyniki w `data/raw/test/*.jsonl`, sha256 w manifescie. Rozlacznosc z treningiem: 0 wspolnych sum sha256 tekstu, 0 wspolnych identyfikatorow (id, hash, url, repo+sciezka), zadnego wspolnego pliku; dowod w `disjointness` w manifescie.
  - tokenizer: byte-level BPE, pretokenizer `o200k` (bez superwordow), bez normalizacji, tokeny specjalne domyslne (3) + 16 zarezerwowanych, `min-frequency` 2, V = 32000, 64000, 100000, 128000 (V liczy tez 256 bajtow i 19 tokenow specjalnych).
  - komenda: `/usr/bin/time -l .venv/bin/tokenizer-train --input "data/raw/train/*.txt" --vocab-size V --pretokenizer o200k --output artifacts/e001/tok-Vk`, potem `tokenizer-eval --tokenizer ... --test <7 plikow .jsonl> --json-out artifacts/e001/eval.json`.
  - wersje: tokenizers 0.23.3, python 3.12.6, commit repo ab19595 (drzewo robocze niezatwierdzone: `fetch_data.py`, `tests/test_fetch_data.py`, wpis w `pyproject.toml`, `data/manifest.json`).
  - dodatkowo: `.venv/bin/python artifacts/e001/bootstrap.py` (parowany bootstrap po dokumentach, 2000 prob, ziarno 20261207, na `artifacts/e001/per_doc.csv` z `tokenizer-eval --per-doc-csv`); `tokenizer-family-cost --models HIPOTEZA-4.2B --base-vocab 64000 --bpt "<V:B/tok,...>"` osobno dla kazdego zestawu. Skrypty i logi w `artifacts/e001/` (poza gitem).
  - szczegol: `tokenizer-eval` dostal zestawy jako `.jsonl`, wiec B/tok jest liczone per dokument (cale dokumenty, tak jak w harnessie slayerlabs), a nie per linia.
- **Wynik:** wszystkie cztery slowniki wyszly dokladnie na zadany rozmiar (32000, 64000, 100000, 128000), odwracalnosc 100% we wszystkich 94000 dokumentow testowych (23500 x 4 tokenizery).

  B/tok (bajty UTF-8 na token), te same dokumenty dla kazdego V, pelne dane w `artifacts/e001/eval.json`:

  | zestaw | dokumentow | 32k | 64k | 100k | 128k |
  |---|---:|---:|---:|---:|---:|
  | pl_finepdfs_edu | 3000 | 3.960 | 4.398 | 4.656 | 4.785 |
  | pl_fineweb2_late | 6000 | 4.160 | 4.657 | 4.955 | 5.107 |
  | pl_wolne_lektury | 1500 | 3.509 | 3.864 | 4.084 | 4.207 |
  | pl_dziennik_ustaw | 2000 | 3.706 | 4.081 | 4.264 | 4.343 |
  | PL razem (bajty / tokeny po zestawach) | 12500 | 3.885 | 4.307 | 4.546 | 4.662 |
  | en_fineweb_edu | 4000 | 4.332 | 4.622 | 4.763 | 4.826 |
  | math_finemath | 3000 | 3.324 | 3.495 | 3.572 | 3.605 |
  | code_python | 4000 | 3.720 | 3.942 | 4.056 | 4.109 |
  | mieszanka 35/33/25/7 (*) | | 3.929 | 4.236 | 4.395 | 4.470 |

  (*) wagi bajtowe probki treningowej (PL 35, EN 33, kod 25, math 7), liczone jako wazona srednia harmoniczna B/tok (`1 / sum(w_d / bpt_d)`); to NIE sa wagi docelowe modelu, tylko mieszanka tej probki.

  Przyrost B/tok w % (tokeny przy mniejszym V / tokeny przy wiekszym V - 1), w nawiasie 95% przedzial z bootstrapu po dokumentach (parowanego: te same dokumenty dla obu V). Podwojenie slownika to 32k->64k i 64k->128k; 64k->100k i 100k->128k to odcinki krotsze niz podwojenie (0,64 i 0,36 podwojenia), nie porownuj ich wprost z progiem 4,7%.

  | zestaw | 32k->64k | 64k->100k | 100k->128k | 64k->128k |
  |---|---:|---:|---:|---:|
  | pl_finepdfs_edu | +11.1 [11.0, 11.2] | +5.9 | +2.8 | +8.8 [8.7, 8.9] |
  | pl_fineweb2_late | +11.9 [11.9, 12.0] | +6.4 | +3.1 | +9.7 [9.6, 9.8] |
  | pl_wolne_lektury | +10.1 [10.0, 10.3] | +5.7 | +3.0 | +8.9 [8.7, 9.0] |
  | pl_dziennik_ustaw | +10.1 [9.8, 10.4] | +4.5 | +1.9 | +6.4 [6.3, 6.6] |
  | PL razem | +10.9 [10.8, 11.0] | +5.5 | +2.6 | +8.2 [8.2, 8.3] |
  | en_fineweb_edu | +6.7 [6.6, 6.8] | +3.1 | +1.3 | +4.4 [4.3, 4.5] |
  | math_finemath | +5.1 [5.0, 5.3] | +2.2 | +0.9 | +3.1 [3.0, 3.3] |
  | code_python | +6.0 [5.9, 6.1] | +2.9 | +1.3 | +4.2 [4.1, 4.3] |
  | mieszanka 35/33/25/7 (*) | +7.8 | +3.8 | +1.7 | +5.5 |

  (przyrosty mieszanki liczone z jej B/tok z tabeli wyzej, bez przedzialu; przedzialy dla odcinkow posrednich w `artifacts/e001/growth.json`.)

  Prog z `tokenizer-family-cost` (HIPOTEZA-4.2B, d=3072, tied, baza 64k): 100k splaca sie przy przyroscie >= 4,2% na podwojenie, 128k przy >= 4,7%. Koszt FLOPs na bajt wzgledem 64k (mniej niz 1,000 = oplaca sie), ze zmierzonych krzywych B/tok:

  | krzywa | 32k | 64k | 100k | 128k |
  |---|---:|---:|---:|---:|
  | PL razem | 1.082 | 1.000 | 0.973 | 0.968 |
  | EN | 1.042 | 1.000 | 0.996 | 1.003 |
  | kod | 1.035 | 1.000 | 0.998 | 1.005 |
  | math | 1.026 | 1.000 | 1.005 | 1.015 |
  | mieszanka 35/33/25/7 | 1.053 | 1.000 | 0.989 | 0.992 |

  Czas i szczytowy RAM treningu (`/usr/bin/time -l`, MacBook, 128 GB RAM, jeden trening naraz, probka 300,07 MB):

  | V | czas (real) | max resident set size | peak memory footprint |
  |---:|---:|---:|---:|
  | 32000 | 14,7 s | 2,20 GB | 1,34 GB |
  | 64000 | 16,6 s | 2,25 GB | 1,38 GB |
  | 100000 | 18,6 s | 2,26 GB | 1,36 GB |
  | 128000 | 20,2 s | 2,27 GB | 1,33 GB |

  Probka nie wymagala zmniejszania (limit z zadania to 30 min na rozmiar). Kara NFD dla polskiego jest duza i prawie nie zalezy od V: +30 do +43% tokenow (32k: 31-41%, 128k: 32-41%); dla EN, math i kodu ok. 0%. Nieuzyte tokeny na tescie rosna z V: 0,29% (32k), 0,57% (64k), 1,33% (100k), 2,23% (128k).
- **Ograniczenia:**
  - pilot 300 MB (PL 105, EN 99, kod 75, math 21 MB). Wielki slownik jest przy takiej probce niedouczony w ogonie (nieuzyte 2,23% przy 128k), wiec kierunek wplywu wielkosci probki na przyrost 64k->128k jest do sprawdzenia wieksza probka (lekcja 2); nie sprawdzono tego. Trening trwa 15-20 s, wiec powtorzenie na kilkukrotnie wiekszej probce jest tanie.
  - waskie przedzialy (okolo +-0,1 pp) obejmuja tylko losowanie dokumentow testowych (bootstrap po dokumentach), jedna probke treningowa i jedno ziarno; to nie jest pelna niepewnosc. Zmiennosci treningu (inna probka, inne ziarno) nie mierzylismy.
  - przyrost mieszanki zalezy od wag; uzyto wag probki treningowej, nie wag docelowych modelu. Wynik dla mieszanki jest tylko ilustracja.
  - zestawy testowe odtworzono wlasnym kodem wedlug opisu procedury; nie mamy wynikow harnessu slayerlabs, wiec nie porownalismy liczb dokumentow ani bajtow (nie ma tam pliku z wynikami). Dwie referencje harnessu byly zmienne (`finemath@main`, `refs/convert/parquet`): przypieto je do commitow z 2026-12-07 i dokumenty mogly sie zmienic.
  - tylko pretokenizer `o200k` (z `\p{M}` w klasach liter); nie porownano innych wzorcow. Kara NFD dla PL jest duza przy kazdym V, to osobny watek.
  - kod to wylacznie Python; matematyka to finemath-4plus (tekst z LaTeX-em); PL to cztery zestawy o roznej domenie (PDF-y edukacyjne, web, literatura, prawo), a trening mial PL z fineweb-2, finepdfs-edu i Wikipedii (bez literatury i prawa).
  - licencje: codeparrot nie ma licencji na karcie (wpis "do sprawdzenia"; w probce sa pliki GPL/AGPL/LGPL); warunki Common Crawl dla zbiorow FineWeb nie sprawdzone; to pilot na wlasne pomiary, nie wydanie danych.
  - ten sam B/tok nie mowi nic o jakosci modelu (rzadkie tokeny, KV-cache, optymalizator poza modelem kosztu).
- **Wniosek** (stosujemy zamrozona regule, prog X = 3,9-6,2%, przyrost 64k->128k): (1) PL: +6,4 do +9,7% (PL razem +8,2%), czyli powyzej calego zakresu X, wiec dla polskiego 128k sie splaca przy kazdym d_model z zakresu; uwaga: Dziennik Ustaw (+6,4%, przedzial 6,3-6,6) jest tuz nad gorna granica 6,2%, a jego dolny kraniec przedzialu lezy zaledwie 0,1 pp nad nia. (2) Matematyka (+3,1%): ponizej zakresu, 128k sie kosztowo nie splaca. (3) EN (+4,4%), kod (+4,2%) i mieszanka (+5,5%) leza w zakresie X, wiec werdykt to **nie rozstrzygniete**: zalezy od prawdziwego d_model (przy 2560 splaca sie, przy 3072 i 4096 nie dla EN i kodu; mieszanka splaca sie przy 2560 i 3072, nie przy 4096). Koszty na bajt z tabeli (d=3072) sa tylko ilustracja jednego punktu zakresu. Roznica 100k vs 128k dla mieszanki (0,989 vs 0,992) jest ponizej 1%, w granicach tego, czego pilot nie rozstrzyga. Pilot rozstrzyga tylko, ze 32k jest wyraznie gorsze (1,053) i ze wynik zalezy od udzialu polskiego w danych docelowych.
  - Kolejnosc: regula zamrozona 11:03:57 (commit 37cbe39), tokenizery E-001 wytrenowane 11:14 (mtime `artifacts/e001/tok-*/tokenizer.json`: 11:14:05 do 11:14:55), czyli po zamrozeniu progu.
  - Agregacja: regula mowi o waznym wyniku tokeny/bajt w agregacji (b) z `docs/benchmark-wazony.md`. Ten wpis podaje krzywe per zestaw oraz "mieszanke" liczona prosciej: wazona srednia harmoniczna B/tok czterech krzywych (PL razem = pula 4 zestawow PL po bajtach, EN, kod, math) z wagami bajtowymi probki treningowej 35/33/25/7 (`artifacts/e001/bpt_specs.json`, MIX_35_33_25_7; przyrost mieszanki bez bootstrapu). To nie jest agregacja (b) ani wagi docelowe. Werdykt w agregacji (b) per zestaw wag bedzie w osobnym wpisie (E-002, w przygotowaniu).
  - Pretokenizer pilota to regex o200k (z `\p{M}`), a kara NFD dla PL i tak wynosi +30 do +43% (`artifacts/e001/eval.json`); sam regex nie usuwa kary NFD, potrzebne sa dane NFD w treningu tokenizera.
  - Co dalej: wpisac wagi docelowe do `tokenizer-weighted`, powtorzyc E-001 na wiekszej probce (kilka ziaren), zdobyc prawdziwe d_model, i dopiero wtedy wybierac miedzy 100k a 128k.

## E-003: kandydaci w klasach rozmiaru, wazony benchmark z bootstrapem

- **Data:** 2026-12-07
- **Hipoteza i progi:** wpis powstal PO przebiegu (podzial na klasy i pytania zadane z gory w zleceniu, ale nie zapisane w dzienniku przed pomiarem). Pytanie 1: czy nasz harness odtwarza liczby skryptow Arka na tych samych dokumentach (warunek: roznica do 0,5%, inaczej STOP). Pytanie 2: jak 21 tokenizerow wypada w klasach rozmiaru. Pytanie 3: werdykt zamrozonej reguly z `PROGI.md` (commit 37cbe39, nie zmieniana; X = 3,9 / 4,7 / 6,2% dla d_model 2560 / 3072 / 4096) dla rodziny Ani 64K -> 128K i naszej 64k -> 128k. Poprzedni krok: `docs/wyniki/e002-szkic.md` (w dzienniku nie ma osobnego wpisu E-002).
- **Konfiguracja:**
  - zestawy testowe: 7 plikow `data/raw/test/*.jsonl`, 23 500 dok. (jak E-001 i E-002); dodatkowo 4 zestawy bench2 Ani odtworzone wlasnym kodem (`pl_flores_dev`, `en_flores_dev`, `pl_web_b`, `en_edu_b`), sha256 zgodne z jej manifestem; dane poza gitem (`data/raw/`).
  - tokenizery: 21 plikow `tokenizer.json` (Slayer v8, Ania 64K/128K/160K/200K z klonu `https://github.com/slayerlabs/tokenizer` commit `e3291b30cd4c`, nasze E-001 32k/64k/100k/128k, 12 znanych modeli); nic z cudzych repo nie uruchamiano; sha256 w `docs/wyniki/e003-kandydaci.md`.
  - kodowanie: `add_special_tokens=False`, bajty z tekstu. Zmiana kodu: `evaluate.measure_file` liczyl wczesniej BOS (Gemma, Bielik, Llama); poprawione, dodany test.
  - wagi: `publiczne-rowne`, `publiczne-kod-mocny`, `publiczne-pl-mocny` oraz nowy `ania-vocab-cost` (PL 35 / EN 30 / kod 18 / agent 10 / matematyka 7 z `vocab_cost.py` linia 14, status "przyklad"; agent POMINIETY, bo nasze zestawy go nie maja, `weighted.py` normalizuje reszte do 100).
  - metoda: bootstrap sparowany po dokumentach 2000 prob (ziarno 20261207, numpy), Dirichlet 10 000 losowan po grupach; oficjalne `tokenizer-weighted` per klasa i profil jako kontrola.
  - komendy: `artifacts/e003/eval.sh`, `analiza.py`, `weighted_klasy.py`, `walidacja.py`, `bench2_odtworz.py` + `eval_bench2.sh` (poza gitem).
  - wersje: tokenizers 0.23.3, Python 3.12.6.
- **Wynik:** pelne tabele w `docs/wyniki/e003-kandydaci.md`, surowe dane w `artifacts/e003/`. Walidacja: v8 i cleanl16 (= Ania 64K) zgodne z `results_corpora.json` Arka do 0,001% na 7 zestawach, bajty identyczne; inne tokenizery do 0,44% (tylko kod Python, jej harness zamienia `\r\n` na `\n`). Klasa ~64k: v8 vs Ania 64K nierozstrzygniete (zalezy od profilu, v8 pierwszy w 84,5% losowan wag, roznica najwyzej 0,6%); na niewidzianym bench2 Ania lepsza (+0,5 do +8,7%). Klasy ~100-131k i ~150-200k: pierwsza rodzina Ani (99,97-100% losowan), nasze 128k drugie, 5,5-7,8% nizej. Regula 128k: Ania 64K->128K +8,2 do +9,0%, powyzej calego zakresu X (oplaca sie przy kazdym d_model); nasze 64k->128k +4,9 do +6,1%: oplaca sie przy 2560 i 3072, nie przy 4096, w ogolnosci nierozstrzygniete.
- **Ograniczenia:** brak domeny agent (wazne dla tokenizerow Slayer i Ani); kod to tylko Python; wagi to przyklady; zbior jest dla Ani "strojony" (jej `bench2_fetch.py`: wybor wariantow na `bench/`), bench2 ma tylko PL i EN (4 z 9 zestawow, pominiete: wiki, agent, kod z GitHub, MCP); nasze E-001 to pilot 300 MB, jedno ziarno, zwykle BPE, rodzina Ani to inny przepis i 8x wiekszy korpus (efektu superwordow nie da sie oddzielic); przedzialy mierza tylko losowanie dokumentow testowych; znane modele ocenione tylko pod katem kompresji.
- **Wniosek:** harness jest wiarygodny (rozjazd do 0,001% wobec skryptow Arka), wiec ranking w klasach mozna czytac, ale z poprawka na status zbiorow. Zamrozona regula daje dla rodziny Ani werdykt "128k oplaca sie" przy kazdym d_model z zakresu, a dla naszego przepisu "zalezy od d_model". Dalej: poznac prawdziwe d_model, wytrenowac nasz wariant na korpusie Ani (rozdzielenie superwordow od danych), dodac domene agent, powtorzyc na wiekszej probce i kilku ziarnach.

## E-004: nasz tokenizer 64k i 128k, siatka ablacji wg prerejestracji

- **Data:** 2026-12-07 (wpis zapisany PRZED treningiem jakiegokolwiek wariantu; pola Wynik, Ograniczenia i Wniosek uzupelnione po przebiegu, patrz nizej).
- **Hipoteza i progi:** regula wyboru i siatka sa zamrozone w `docs/projekt-tokenizera.md` (commit be854c2: prerejestracja plus poprawka z sekcji 7) i nie zmieniamy ich po zobaczeniu wynikow. Reguly 128k: `PROGI.md` (commit 37cbe39), bez zmian. Doprecyzowania wykonawcze, ustalone przed pierwszym treningiem:
  1. "Poprawa" wariantu W wzgledem bazy B to (b)/(b) - 1 w profilu `publiczne-rowne` (wazona srednia harmoniczna B/tok z 7 zestawow testowych), czyli o ile mniej tokenow na bajt; przedzial 95% z parowanego bootstrapu po dokumentach (2000 losowan, ziarno 20261207, te same indeksy dokumentow dla wszystkich wariantow).
  2. "Domena z waga" to 7 zestawow z `publiczne-rowne`; wariant odpada, gdy przedzial 95% zmiany B/tok w ktorejkolwiek z nich lezy calkowicie ponizej -2%. Domena agent (zbior rozwojowy) jest raportowana osobno i NIE wplywa na regule (profil `publiczne-rowne` jej nie ma).
  3. Procedura "po kolei od najwiekszego": pojedyncze zmiany wzgledem domyslnego, przyjete przez regule, szereguje sie wg punktowej poprawy malejaco; potem retrenuje sie kombinacje (domyslny + najwieksza, potem + nastepna...) i kazda nastepna przyjmuje sie tylko, gdy kombinacja przechodzi ten sam test wzgledem aktualnie przyjetego przepisu. Warianty z jednej osi (bez superwordow, words4, superwordy 1/8) to alternatywy, a nie kroki.
  4. Bramki twarde a, b, c (`tokenizer-gates`) i NFD <= 1,10 (bramka d, odpada) sprawdzane PRZED pomiarem kompresji. Determinizm: dwie budowy domyslnego 64k, ten sam sha256.
  5. Dirichlet (jak w E-002) i bootstrap per domena sa raportowane, ale Dirichlet nie wchodzi do reguly. Porownania z v8 i Ania 64K/128K tylko informacyjnie (zbior rozwojowy byl dla Ani strojony), tylko na 7 zestawach.
  6. Wszystkie warianty z `--stage2-sample-every 1` (etap 2 uczy sie z calej probki), `--nfd-frac 0.2` (poza osia NFD 0), `--digits single` (poza osia cyfr), regex bazy `o200k-nl`, `--max-token-bytes 32`, `--min-frequency 2`, `--min-pair-count 2`, specjalne `configs/special_tokens.json` (256 ID na koncu 64k). Domyslny 64k: `--base-vocab 49152 --total-vocab 65536`; domyslny 128k osobno: `--base-vocab 98304 --total-vocab 131072`.
- **Konfiguracja:**
  - dane treningowe: probka 2 z domena agentowa, proporcje PL 35 / EN 28 / kod 25 / agent 7 / matematyka 5: `data/raw/train-2-300-agent/` (wpis `train_samples["2-300-agent"]` w `data/manifest.json`, 66 288 dok., rozlaczna z testem: sha256 i identyfikatory) oraz do osi "dane 1 GB" `data/raw/train-2-1000-agent/` (ta sama pula wierszy i ziarno, wiec 300 MB jest prefiksem 1 GB tam, gdzie pula wystarcza). sha256 plikow w manifescie (`tokenizer-fetch-data --verify`). Probka 2 jest rozlaczna z pilotem (probka 0) i z probka 1 z konstrukcji (inne grupy wierszy albo inny plik).
  - zestawy testowe i rozwojowe: 7 zestawow `data/raw/test/*.jsonl` (23 500 dok., jak E-001..E-003) plus zbior rozwojowy agenta `data/raw/dev/agent_dev.jsonl` (te same zrodla co trening: glaive i SWE-agent, pula wierszy nr 3 rozlaczna z probkami 1 i 2; status "te same zrodla co trening", zawyza wynik agenta wszystkich naszych wariantow jednakowo).
  - narzedzie: `tokenizer-train-super` z nowymi osiami `--scope none` (bez superwordow) i `--nl-indent` (nowa linia z wcieciem do 16 spacji/tabow), testy w `tests/test_superbpe.py`, `tests/test_fetch_agent.py`.
  - siatka 64k (300 MB, o ile nie napisano inaczej): domyslny; bez superwordow; words4; superwordy 1/8 (`--base-vocab 57344`); `--nl-indent`; `--digits group3_right`; `--nfd-frac 0`; dane 1 GB; plus ablacja regexu bazy (zwykle BPE `o200k` vs `o200k-nl`, `--scope none`). Siatka 128k: domyslny osobno; domyslny zagniezdzony (`--nest-from` domyslnego 64k); bez superwordow.
  - pomiar: `tokenizer-eval --per-doc-csv`, analiza numpy (`artifacts/e004/analiza.py`, jak `artifacts/e003/analiza.py`), kontrola punktowa `tokenizer-weighted`.
  - wersje: tokenizers 0.23.3, Python 3.12.6, commit repo be854c2 plus niezatwierdzone zmiany `superbpe.py`, `fetch_data.py` i testow.
- **Wynik:** pelne tabele w `docs/wyniki/e004-ablacje.md`, surowe dane w `artifacts/e004/` (`pd_*.csv`, `step_*.md/json`, `gates/`, `logs/`, `final.md`, `boundary.md`). Kolejnosc zdarzen: wpis powyzszy zapisany przed pierwszym treningiem; w trakcie treningu koordynator dopisal sekcje 8 prerejestracji (osie `\n` z wcieciem i cyfry po 3 tylko do raportu kosztu, bez kombinacji), przed odczytem jakiegokolwiek wyniku; po niej zatrzymano 4 zaplanowane kombinacje, a wczesniej zbudowana `d3r_nli64` nie jest uzywana w regule. Bramki: bez superwordow (64k i 128k) odpada na bramce b (2 tokeny nieosiagalne: ` I'`, ` you'`), NFD 0 odpada na bramce d (1,359); reszta przechodzi, determinizm potwierdzony (def64 i def64b: ten sam sha256). Wzgledem def64 ((b) 4,3311 B/tok): words4 -1,72% [-1,74; -1,69], 1/8 -1,13% [-1,17; -1,10], bez superwordow -12,81% [-12,93; -12,69], dane 1 GB +0,38% [+0,36; +0,41] (jedyna zmiana przyjeta przez regule), poza regula: nl-indent +1,83% [+1,79; +1,86], cyfry po 3 +3,26% [+3,10; +3,44], NFD 0 +0,45% (odpada). Przepis 64k wg reguly: domyslny na 1 GB (data1g64). 128k: osobny +8,64% [+8,57; +8,71], zagniezdzony +9,16% [+9,09; +9,23] wzgledem data1g64 (przy 300 MB +8,43% i +8,95% wzgledem def64), przedzial w calosci powyzej 6,2%; zagniezdzony lepszy od osobnego o +0,48% [+0,46; +0,50] (PL gorzej o 0,3-0,75%, reszta lepiej). Wzgledem Ani 64K -2,63%, wzgledem Ani 128K (nested) -3,41% na naszym zbiorze rozwojowym, informacyjnie. Granica promptu po nowej linii: def64 0-42% dokumentow z roznym kodowaniem zaleznie od domeny, bez superwordow 0%.
- **Ograniczenia:** jedna probka i jedno ziarno na wariant; 1 GB to nadzbior 300 MB; agent_dev to "te same zrodla co trening" (zawyza, poza regula); przy 128k nie powtorzono wszystkich osi; czasy treningu z obciazonej maszyny; ablacja regexu tylko dla zwyklego BPE; bez zbioru koncowego i bez testu na modelu (nl-indent i cyfry czekaja na taki test); porownanie z v8 i Ania informacyjne (inny korpus, zbior rozwojowy strojony dla Ani).
- **Wniosek:** wg zamrozonej reguly przepis to domyslny na 1 GB; superwordy (zakres `line`, 1/4 slownika) sa kluczowe (-12,8% bez nich), words4 i 1/8 nie wygrywaja; 128k oplaca sie przy kazdym d_model z zakresu, a zagniezdzenie rodziny nie kosztuje kompresji. Osie nl-indent i cyfry sa do decyzji zespolu po tescie na modelu (potencjal +1,8% i +3,3%). Dalej: zbior koncowy (zrodla w sekcji 8 pliku wynikow), test na malych modelach, recykling martwych tokenow (osobny agent).

## 2026-12-08 - v0.2, rundy 1-4 (CPU Vast, noc)

Cztery rundy (50 buildow) na mieszance z EU/CHAT/NOTATION. Najlepsza rodzina L_nl (EU 15, CHAT 10, NOTATION 10,
limit superwordu 8 tokenow bazy, filtr nlruns): 128k +7.6% wzgledem v0.1 128k, 64k +6.7% wzgledem v0.1 64k.
Regres PL/EN/CODE przy rownym rozmiarze (PL -4.9% przy 128k), wiekszy udzial PL to gra o sumie zerowej.
Szczegoly: `docs/wyniki/v02-wnioski.md`. Kandydaci: `artifacts/kandydaci-v02/` (SHA256SUMS).

## 2026-12-08 - v0.2, runda 5 (priorytet PL)

Runda 5: 8 rodzicow 64k i 8 dzieci 128k; udzial PL 35 / 42 / 50% z rozszerzona pula PL, potem EU, NFD i notacja przy PL 42%.
L_nl odtworzony bit w bit (2bd3fd60), paczka wynikow sha256 489c19a2a6c487be6f532ede001059e52c76d26a17fc9ee9cbf5bae581cdd6ac.
Regula: PL >= v0.1 przy rownym rozmiarze, potem najlepsza srednia z 7 osi. Formalnie wygrywal P42_nfd0 (64k 4,0640), ale po tescie NFD decyzja: zwyciezca **P42** (PL 42%, pule ext, nfd 0,2): 64k 4,0330 (+4,66% vs v0.1, PL +0,74%, EN -3,62%, CODE -4,62%, MATH -1,51%, sha 8faa6ea4), 128k sha a47c674c. Przy rownym slowniku (128k vs v0.1 128k): +5,56%, PL +0,48%, EN -3,68%, CODE -4,45%, MATH -1,71% (regresy sa tez przy 128k). P42 kosztuje 0,77% sredniej wzgledem P42_nfd0 na dev w NFC. L_nl ma wyzsza srednia, ale PL -5,22% przy 64k. NFD 0 bije 0,1 i 0,2 na obecnym zbiorze dev (NFC), ale na PL w NFD traci ok. 24-26% B/tok (v0.1 i P42 domyslny ok. 2%; brak normalizera w kazdym tokenizerze): P42_nfd0 odpada (brak gwarancji NFC); EU 10% i notacja 5% bez zysku.
Bramki a-f i B OK, superwordy >8: 0. Prog rozlacznosci: rundy z MAX_SHARED_FRAC=0.1 (nakladanie dokumentow 0, ale 7,9% dlugich linii dev >= 80 znakow jest w treningu, glownie boilerplate kodu i matematyki); kontrola przecieku `artifacts/r5/leak_check/`: ok. 10% dokumentow dev w pl_finepdfs_edu i pl_fineweb2_late ma taka linie, po usunieciu delty PL przesuwaja sie najwyzej o 0,018 pp (P42 vs v0.1 +0,736 -> +0,741, vs L_nl +6,283 -> +6,268), wiec przewaga ext nie jest przeciekiem.
Bliźniak bez superwordow P42_ns zbudowany (`remote/grid_r5n.json`, `artifacts/r5n/x/results`, tgz sha256 76d68bcf57441fd0b11296c6b6f895005815bfc8e05cf94097a81c33c1ff28e5, tokenizer sha 20ca11a6, scope none, vocab 65536, bramki twarde OK, srednia 7 osi 3,5658, -7,46% vs v0.1). Pierwsza proba P42_nfd0_ns porzucona po wyniku NFD; jedno ponowne uruchomienie padlo, bo nie ustawiono MAX_SHARED_FRAC=0.1.
Wyniki E-007 (2026-12-08, modele 30M, rowne bajty, 3 ziarna): superwordy kosztuja BPB. P42ns vs P42: -3,89% przy rownych bajtach, -2,15% przy rownych krokach (czysty efekt tokenizera); ours-nosuper64 vs v0.1-64k przy rownych krokach ok. -2,4%. L_nl, P42 i v0.1-64k nieodroznialne w BPB (PL 1,3846/1,3850/1,3872), lepsza kompresja PL P42 nie dala lepszego BPB. Udzial jezykow nie rusza BPB (P42ns-eqsteps 1,2350 vs ours-nosuper64-eqsteps 1,2338). Zakres: tylko 30M i domeny PL/EN/kod/math/agent, bez EU/CHAT/NOTATION; nie przenosi sie na 4B. Do decyzji: kryterium kompresja czy BPB.
Szczegoly: repo tokenizer-pl-en-4b, galaz feat/e007-model-ab, docs/wyniki/e007-wyniki.md.
Szczegoly: `docs/wyniki/v02-r5-summary.md`.
