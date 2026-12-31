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

## E-006: osie z sekcji 10-11, kandydaci koncowi, zbior koncowy i pomiar koncowy

- **Data:** 2026-12-07/08 (wpis zapisany PRZED treningiem jakiegokolwiek wariantu E-006 i przed pomiarem czegokolwiek na zbiorze koncowym; pola Wynik, Ograniczenia i Wniosek uzupelnione po przebiegu, patrz nizej).
- **Hipoteza i progi:** regula wyboru: `docs/projekt-tokenizera.md` sekcja 4 (zmiana wzgledem aktualnego przepisu przyjmowana tylko, gdy przedzial 95% poprawy wazonego (b) jest w calosci > 0 i zadna z domen z waga nie ma przedzialu w calosci ponizej -2%; po kolei od najwiekszego; kombinacje retrenowane i potwierdzane), osie z sekcji 9-10, rodzina lancuchowa z sekcji 11, regula 128k z `PROGI.md` (bez zmian). Os agentowa (Hermes) przy regule liczonej na 7 zestawach BEZ agenta bedzie bliska zera: stosujemy regule mechanicznie, a przyjecie osi pod agentow jest decyzja czlowieka (sekcja 9), wiec zysk na agent_dev nie jest podstawa przyjecia. Zbior rozwojowy do osi: 7 zestawow z `data/manifest.json`; agent_dev (render natywny) i agent_dev_hermes (ten sam zrodlowy zbior w renderze Hermes) raportowane osobno, poza regula.
- **Odstepstwa i doprecyzowania zapisane przed treningiem:**
  1. **Bramka b (nieosiagalne tokeny), nowa definicja** (zmiana `gates.py`, test `tests/test_gates.py`): token jest nieosiagalny, gdy NIE daje sie go otrzymac ani z kodowania wlasnych bajtow, ANI w kodowaniu `token + s` lub `s + token` dla `s` z krotkiej, ustalonej listy (znaki ASCII 0x20-0x7E, nowa linia, tabulacja, CRLF, ą ę ł ó ż é; lista `CONTEXT_STRINGS`, bez dobierania pod konkretne tokeny). Powod: tokeny ` I'` i ` you'` bez superwordow nie powstaja ze swoich bajtow (regex trzyma ` I'm` w jednym kawalku), ale powstaja w ` I'M`, ` I'VE`, ` you'D`. **Diagnoza wbrew oczekiwaniu: w prawdziwym korpusie wystepuja, ale skrajnie rzadko** (0 w pierwszych 50 MB EN treningu; w calym 1 GB probki 2 jest 7 linii z ` I'`/` you'` + wielka litera i po kodowaniu nosuper64 daje to 5 wystapien ` I'` i 0 ` you'`), wiec to jest token osiagalny, ale praktycznie nieuzywany, a nie "uzywany na korpusie"; definicja z duzej probki (przyklad z zadania) niczego by nie zmienila, dlatego zastosowano konteksty syntetyczne, i to jest wyjscie poza przyklad z zadania. Nowe liczby: nosuper64 0 nieosiagalnych (2 tylko w kontekscie), nosuper128 0 (2), reg_o200k_none64 0 (2), Ania 64K 0 (0), Ania 128K 0 (0), v8 **73** (75 wg starej definicji; 2 w kontekscie to `\n//` i `\r\n/`). Wyniki: `artifacts/e006/gates_diag/`. Stare liczby E-004 (odpadniecie nosuper64/128 na bramce b) zostaja w historii, ale wariant bez superwordow przy nowej definicji bramke b przechodzi; przegrywa i tak regula (-12,8%).
  2. **Metryka granicy promptu** (`artifacts/e006/boundary.py`): wariant B z E-004 rozcinal ciagi bialych znakow z nowa linia (`\n\n`, `\r\n\r\n`, `\n\t\n`), ktore regex bazy kodowal jako jeden kawalek, wiec "rozjazd" byl artefaktem metryki. Nowy B: podzial po koncu maksymalnego ciagu bialych znakow zawierajacego wylosowana nowa linie, po jego ostatniej nowej linii. Wynik po poprawce: 0,0% dla def64, nosuper64 i Ani 64K we wszystkich 8 zestawach, v8 0,4% tylko na agent_dev (prawdziwe przypadki `}\n//`: superword v8 przez nowa linie). Raport tylko informacyjny, bez wplywu na regule.
  3. **Format Hermes dla agenta** (`fetch_data.render_glaive_hermes`, testy w `tests/test_fetch_agent.py`): zrodlo glaive przepisane na blok `<tools>` (jeden obiekt JSON `{"type": "function", "function": {...}}` na linie), wywolania `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` z argumentami jako obiektem JSON, odpowiedzi `<tool_response>\n...\n</tool_response>` jako tura `USER:`, role `USER:`/`ASSISTANT:`; napisy `<|...|>` zrodla usuniete. SWE-agent bez zmian. To propozycja renderu do testu tokenizerow, decyzja o szablonie czatu nalezy do zespolu. Przy kazdym wariancie podajemy liczbe tokenow przykladowego wywolania `<tool_call>\n{"name": "get_weather", "arguments": {"city": "Kraków"}}\n</tool_call>` (E-006 pkt 3a). Znaczniki `<tool_call>` i `<tools>` nie sa nigdzie tokenami specjalnymi (sprawdzone w naszym, v8, v9, Ani 64K/128K i pOnczek 64K/96K/128K; Ania ma je jako zwykle tokeny slownika), wiec tryb kodowania nie zmienia ich liczby tokenow.
  4. **Udzialy mieszanki**: 7% = PL 35 / EN 28 / kod 25 / agent 7 / matematyka 5 (jak data1g64); 15% = PL 35 / EN 24 / kod 21 / agent 15 / matematyka 5 (EN i kod pomniejszone proporcjonalnie: 28 -> 23,8 i 25 -> 21,2, zaokraglone do calkowitych, bo `parse_mix` chce calkowitych). Pula wierszy SWE-agent probki 2 ma tylko ok. 39 MB (2 grupy wierszy), a 15% wymaga 75 MB, wiec braki SWE dobieramy z innych plikow tego samego zbioru (`data/train-00001-of-00012.parquet`, `...00002...`, nieuzywane ani w probkach, ani w zbiorze rozwojowym; opcja `Source.topup_paths`, wpis `topup_from_other_files` w manifescie). Glaive (apache-2.0) wystarcza z puli w 75 MB. Faktyczne udzialy po pobraniu sa w `data/manifest.json` (`train_mix`).
  5. **Superwordy 3/8 i 1/2** przy 64k: `--base-vocab 40960` (superwordow 24320 = 37,2% z 65 280 zwyklych ID) i `--base-vocab 32768` (32 512 = 49,8%); wzor jak 1/4 = baza 49152 i 1/8 = baza 57344 w E-004.
  6. **Recykling martwych tokenow**: `tokenizer-recycle` na przepisie, ktory regula wybierze; `--input` = korpus etapu 2 przepisu, `--usage-input` = probka treningowa rozlaczna z korpusem etapu 2: sample 1, 300 MB, z ta sama mieszanka i renderem agenta co przepis (`train-1-300-agent*`; sample 3 odpada, bo jej pula to zbior rozwojowy agenta; `train-1-300` bez agenta odpada, bo tokeny agentowe wyszlyby jako martwe), `--min-count 1` (uzycie zero) i domyslne `--usage-sample-every`, `--stage2-sample-every`, `--min-pair-count` z config.json wejscia. Nigdy testy. Po recyklingu bramki; rodzina zagniezdzona budowana PO recyklingu 64k.
  7. **Procedura "po kolei od najwiekszego"** (sekcja 4 pkt 3 z E-004): pojedyncze zmiany wzgledem `data1g64` (nie nowe wspolne bazy); przyjete szereguje sie wg punktowej poprawy; kombinacje (domyslny + najwieksza, potem + nastepna) trenuje sie i przyjmuje tylko, gdy przechodza ten sam test wzgledem aktualnie przyjetego przepisu. Warianty z jednej osi (3/8, 1/2, a tez 7% i 15% agenta) to alternatywy. Os agentowa liczy sie tu wg reguly na 7 zestawach, wiec przy bliskim zeru zostaje wariant domyslny, a wariant agentowy 15% jest zachowany jako czwarty kandydat (`64k-agent`, sekcja 11).
  8. **Rodzina lancuchowa** (sekcja 11): 96k `--nest-from` wybranego 64k, 128k `--nest-from` 96k; sprawdzenie prefiksu ID i tokenow specjalnych w calym lancuchu oraz bramek; dodatkowo 128k zagniezdzony bezposrednio na 64k (informacyjnie, jak w E-004) i, jesli reguly nie przyjma osi agentowej, 64k-agent jako czwarty wariant. Szybkosci tokenizacji nie mierzymy (osobny agent).
- **Zbior koncowy (nie mierzony do czasu wpisu ponizej):** zbudowany `python -m tokenizer_lab.final_set build` (kod `src/tokenizer_lab/final_set.py`, testy `tests/test_final_set.py`), pliki `data/raw/final/*.jsonl` (poza gitem), manifest `data/final_manifest.json` z rewizjami, plikami zrodlowymi i sha256. Zrodla, rewizje i liczby w `docs/wyniki/e006-final.md`. Rozlacznosc: lista uzytych plikow z manifestow naszych (probki 0-2, testy, dev, bench2 z E-003), `Ania/tok64k` (corpus, bench, bench2, excluded), v8, v9base56c, v9 (galaz `origin/arek-slayer-v9-64k`) i pOnczek (`Aleksander O/pOnczek/results/corpus_manifest.json`) w `artifacts/e006/used_sources.json` (skrypt `used_sources.py`); kontrola identyfikatorow dokumentow z wszystkimi uzytymi plikami tych samych repo i repo siostrzanych oraz kontrola 13-gramow z naszymi danymi: `artifacts/e006/disjoint.py`. Sha256 plikow zbioru koncowego i pliku wag zapisane w osobnym akapicie "Zamrozenie przed pomiarem koncowym" nizej (po kontroli rozlacznosci).
- **Pomiar koncowy (protokol zamrozony przed treningiem):** jeden raz, `artifacts/e006/final_measure.py` (przepuszczony na sucho na zbiorze rozwojowym przed dotknieciem zbioru koncowego); tryb kodowania: napisy tokenow specjalnych liczone jak zwykly tekst dla wszystkich tokenizerow (`--literal-specials`), `add_special_tokens=False`; wagi `configs/wagi/final-rowne.json` (jak `publiczne-rowne`: po 25% na grupe pl, en, matematyka, kod; PL trzy zestawy po rowno; agent osobno); bootstrap sparowany po dokumentach, 2000 losowan, ziarno 20261207. Pary wedlug rozmiaru slownika: 64k: nasz 64k (i 64k-agent) vs v8, v9, Ania 64K, pOnczek 64K; 96k: nasz 96k vs pOnczek 96K (informacyjnie); 128k: nasz 128k lancuchowy (i 128k bezposrednio na 64k, informacyjnie) vs Ania 128K i pOnczek 128K; odniesienia: nasze data1g64 i nested128_1g z E-004. Wygrana wg sekcji 8 pkt 3: przedzial 95% roznicy wazonego (b) w calosci > 0, ten sam rozmiar slownika, bramki naszego tokenizera zaliczone; przedzial w calosci < 0 to przegrana, inaczej remis. Agent (`agent_hermes_final`) raportowany osobno ta sama regula. Po pomiarze niczego nie zmieniamy.

- **Zamrozenie przed pomiarem koncowym (2026-12-07, po kontroli rozlacznosci i filtrze nakladania, przed jakimkolwiek pomiarem na tych plikach):** zbior koncowy `data/raw/final/*.jsonl`, sha256 plikow `.jsonl` (kolumny: zestaw, zrodlo@rewizja, dokumenty po filtrze, bajty UTF-8, sha256):

  | zestaw | zrodlo | dok. | bajty | sha256 |
  |---|---|---:|---:|---|
  | pl_fineweb2_final | HuggingFaceFW/fineweb-2@af9c1333 | 1806 (usunieto 194) | 5461786 | `0c6d7c88ee3f344f366e0d3f92423b7ad57a47e7570610f31039d9c39e0b31eb` |
  | pl_finepdfs_edu_final | HuggingFaceFW/finepdfs-edu@9cfabe21 | 1424 (usunieto 76) | 16809114 | `d85438b6dccfbcf2cd6b6836e8fc1bb2d8358ac400038dccb2cef66cf3494967` |
  | pl_biblioteka_nauki_final | SlayerLab/polish-dynaword@cc80dd9a | 999 (usunieto 1) | 31676975 | `f56ee941e7f2a353a6278ffd7f6e8cccf92c9900e5e4138c506bc02d0b8ac6d2` |
  | en_fineweb_edu_final | HuggingFaceFW/fineweb-edu@87f09149 | 1917 (usunieto 83) | 8122338 | `251c09d8798a9e910d4d1501ad0b0eb13fa826b09ece1a2434b33d7285cb22de` |
  | math_finemath_final | HuggingFaceTB/finemath@e92b25a6 | 1295 (usunieto 205) | 6116098 | `a9cc0b3600c9561b9088ab352e7b84f87154d2eef3af4b4f7b245f8a005a2b00` |
  | code_python_final | common-pile/stackv2_edu_filtered@c354dbe8 | 1841 (usunieto 159) | 8714354 | `e779b893d7b30ee950137c188463b26f350282aa5c464254699a3482fdf701c3` |
  | agent_hermes_final | lambda/hermes-agent-reasoning-traces@b92885e4 | 1000 (usunieto 0) | 51516344 | `9e6819cfef464353dccd5171d24cb39487161ac2820795b8e3a0cbaca2f93762` |

  Plik wag `configs/wagi/final-rowne.json` sha256 `79534413681661a01f979df0b4fc239ddb92f9ad75688906d26802a70f8f4b95`. Filtr: z kazdego zestawu usunieto dokumenty, w ktorych >= 20% probkowanych 13-gramow (crc32 % 16 == 0) wystepuje w NASZYCH danych (probki 0-2, testy, dev); powod: kontrola przed filtrem pokazala 4-14% takich dokumentow w zestawach web, matematyce i kodzie (kopie tych samych tekstow, `artifacts/e006/disjoint_before_filter.json`); po filtrze 0 dokumentow >= 20% (`artifacts/e006/disjoint.json`, `disjoint_text_after.log`). Kontrola identyfikatorow dokumentow (id/url) z plikami konfiguracji siostrzanych: 0 wspolnych (finepdfs-edu vs finepdfs 000_00003, fineweb-edu 100BT vs 10BT 000_00000 i 001_00000, finemath, fineweb-2). Rozlacznosc plikow zrodlowych z `used_sources.json`: brak uzycia przez kogokolwiek (kod: tylko `stack-edu-0080.json.gz`; agent: lambda/hermes-agent-reasoning-traces, nieuzywane przez nikogo). **Nie sprawdzono** tekstowo (brak ich danych na dysku) nakladania z korpusami v8, v9, tok64k i pOnczek: tam jedyna kontrola to nazwy plikow i id konfiguracji siostrzanych; w szczegolnosci kod Stack v2 moze miec kopie plikow z korpusow opartych o The Stack v1 / GitHub (github-code-clean, the-stack-smol-xl), a FineWeb-Edu 10BT pOnczka to inna probka tej samej puli co 100BT.
- **Zmiana zakresu (2026-12-07 wieczorem, od Dario, przed pomiarem koncowym):** NIE mierzymy tokenizerow spoza naszego repo (v8, v9, Ania, pOnczek) i nie robimy z nimi porownan; pomiar koncowy obejmuje tylko nasze warianty wzgledem naszego punktu odniesienia `data1g64`. Zapisy o parach z cudzymi tokenizerami w akapicie "Pomiar koncowy" powyzej sa przez to uchylone; kontrola rozlacznosci zbioru koncowego z manifestami innych zostaje bez zmian. Wczesniej policzone diagnozy (bramka b, granica promptu dla cudzych tokenizerow) zostaja w `artifacts/e006/`, ale nie sa opisywane w wynikach.

- **Kandydaci ustaleni przed pomiarem koncowym (2026-12-07 wieczorem; wyniki osi na zbiorze rozwojowym w `docs/wyniki/e006-final.md`):** 64k = `rec_sw12_64` (domyslny przepis, superwordy 1/2 `--base-vocab 32768`, po recyklingu; krok 1 `sw12_64` +0,174% [+0,152; +0,205], krok 2 recykling +0,01% [+0,01; +0,01] wzgledem `sw12_64`; sw38 +0,172% byl rownorzedny i nie wybrany, bo mniejszy punktowo; Hermes 7% -0,01%, Hermes 15% -0,34%, oba odrzucone regula), determinizm: dwie pelne budowy `sw12_64` i dwa recykle daja ten sam sha256; 64k-agent = `h15_64` (domyslny przepis na danych z Hermes 15%, odrzucony regula, zachowany jako czwarty wariant); rodzina 96k `--nest-from` 64k, 128k `--nest-from` 96k, plus 128k bezposrednio na 64k (informacyjnie), prefiks ID i specjalnych sprawdzony (`prefix_check.py`), bramki zaliczone. Pliki `artifacts/e006/kandydaci/{64k,96k,128k,128k-direct-informacyjnie,64k-agent}/`. Zestaw tokenizerow do pomiaru koncowego (`artifacts/e006/final_candidates.json`; odniesienia z E-004 to `data1g64` i `nested128_1g`), sha256:

  | nazwa | plik | sha256 |
  |---|---|---|
  | ref64 | `artifacts/e004/tok/data1g64/tokenizer.json` | `7681a7653971016f3d69d9b55c447d49974f0bd74550fd052725745eb4fd1653` |
  | ours64 | `artifacts/e006/kandydaci/64k/tokenizer.json` | `78d807d8489201392b0e9296facf4c8529f10d2f7c72b347c6306e9a04ff4bdf` |
  | ours64agent | `artifacts/e006/kandydaci/64k-agent/tokenizer.json` | `14f3745a8145756f31274514548abfb22e6ec75b2a124ee693808ab641d50610` |
  | ours96 | `artifacts/e006/kandydaci/96k/tokenizer.json` | `1ce36c153bc3dc2c894427a8a9b5cfcd0eac23fd3ecfb70f05aa10a14bb343df` |
  | ours128 | `artifacts/e006/kandydaci/128k/tokenizer.json` | `2ba4e42c180f8b82a43693e395970bd02435ceb962630679ccf5e300b0dd253e` |
  | ours128direct | `artifacts/e006/kandydaci/128k-direct-informacyjnie/tokenizer.json` | `8bad61444284b1446aa645e9624ace4c85e6561fb5744b3dc43e14ba687c515b` |
  | ref128 | `artifacts/e004/tok/nested128_1g/tokenizer.json` | `d688692edff457a7bb672f44fc7310f5aa29c948d547bf15cd20ad6c0fcb31c3` |

  Pary i regula 128k w `final_candidates.json` (`_pairs`, `_rule128`); zbior wag i tryb kodowania jak w akapicie 'Pomiar koncowy'. Sha256 pliku `final_candidates.json` w momencie pomiaru: `44ac5dcd34ed49a7f747fca2bfcd1e9565ec102de1a4474919ed317b06693267`.
- **Koszt przeniesienia przepisu 64k na 128k, zmierzony na zbiorze rozwojowym PRZED pomiarem koncowym (wyjatek projektowy z sekcji 4/7 pkt 2, ta sama metoda):** nasz 128k lancuchowy (`rec_sw12_64_128`, superwordy 1/2 na starcie i recykling 64k) ma (b) 4,7413 B/tok na 7 zestawach, a `nested128_1g` z E-004 (przepis domyslny, 1/4) 4,7457: roznica -0,09% [-0,10; -0,08] (zadna domena z waga ponizej -2%; najwiecej traci PL: fineweb-2 -0,26%, finepdfs -0,23%). 128k bezposredni na 64k i lancuchowy sa sobie rowne (-0,0008% [-0,0017; +0,0001]). Zmiana przyjeta przy 64k (superwordy 1/2) nie przenosi sie wiec na korzysc przy 128k; kandydatow to nie zmienia (rodzina z jednego przepisu wg sekcji 11). Nowa wiedza z E-005 (modele 30M, rowne bajty, 3 ziarna, od koordynatora): nasz tokenizer bez superwordow ma BPB o 4,0% nizszy niz def64 z superwordami 1/4, a def128 jest gorszy od def64 o 3,5%; osie z wiekszym udzialem superwordow (3/8, 1/2) mierzymy wiec tylko jako kompresje, a wynik modelowy przemawia przeciw nim. Dodatkowo (zalecenie przegladu przed pomiarem): trenujemy osobny 128k informacyjnie na tym samym przepisie (`sep128_sw12`, `--base-vocab 65536 --total-vocab 131072`, potem recykling).
- **Ostrzezenie o zbiorze koncowym:** stan zamrozony to `final_set build` plus `artifacts/e006/filter_final.py`; ponowne `final_set build` nadpisze pliki wersja bez filtra nakladania.

- **KOREKTA zamrozenia zbioru koncowego (2026-12-07 pozno, nadal przed jakimkolwiek pomiarem na nim; zastepuje tabele sha256 z akapitu 'Zamrozenie przed pomiarem koncowym'):** pierwsze skanowanie 13-gramow pominelo katalogi `train-2-1000-agent-h15` (dane kandydata 64k-agent: dodatkowe SWE z pliku 00001 i wiecej glaive). Po skanie z nimi usunieto jeszcze 16 dokumentow (>= 20% 13-gramow wspolnych), kontrola po filtrze: 0 dokumentow >= 20% w kazdym zestawie (`artifacts/e006/disjoint_text_final.log`). Aktualne sha256 `.jsonl`:

  | zestaw | dok. | bajty | sha256 |
  |---|---:|---:|---|
  | pl_fineweb2_final | 1804 (usunieto lacznie 196) | 5457169 | `775aeb2eef880f639b8e2722f2ac2092dab0d12a6dcb478ef0d8c7d9880fa58f` |
  | pl_finepdfs_edu_final | 1423 (usunieto lacznie 77) | 16807444 | `66b21aa1bb9fa3b34b233245d4120ca6c2cda6d35960ca52b3f45ecf8c525f82` |
  | pl_biblioteka_nauki_final | 999 (usunieto lacznie 1) | 31676975 | `f56ee941e7f2a353a6278ffd7f6e8cccf92c9900e5e4138c506bc02d0b8ac6d2` |
  | en_fineweb_edu_final | 1913 (usunieto lacznie 87) | 8116727 | `e66101a05383c19c411f8c77a800d042fc25509eb3b1bdad62070acc339a129f` |
  | math_finemath_final | 1290 (usunieto lacznie 210) | 6109283 | `56951356a2cf8f3fc14751ff04b6214685253ef142563c7c317a50ef9f22b109` |
  | code_python_final | 1837 (usunieto lacznie 163) | 8711214 | `ac4ae6c1d4c46a6af8d762479386a49e8844fd8f4e25b94070293a17819a7e30` |
  | agent_hermes_final | 1000 (usunieto lacznie 0) | 51516344 | `9e6819cfef464353dccd5171d24cb39487161ac2820795b8e3a0cbaca2f93762` |

  Plik wag `configs/wagi/final-rowne.json` bez zmian, sha256 `79534413681661a01f979df0b4fc239ddb92f9ad75688906d26802a70f8f4b95`.

- **Dopisek przed pomiarem koncowym:** dodany osobny 128k informacyjnie (`ours128sep` = `rec_sep128`: `--base-vocab 65536 --total-vocab 131072`, superwordy 1/2, recykling na sample 1; bramki zaliczone), sha256 `205da0a128cf1891cf3d831dfa5d3022645f31b7f1116dce49a9ff96ae36d0f0`; do par dopisane `ours128sep` vs `nested128_1g`, `ours128` vs `ours128sep` i regula 128k `ours64 -> ours128sep`. Sha256 `final_candidates.json` po zmianie (zastepuje poprzedni): `848fef1dba1e52c82a3a9f5df7cf8a0ae30439b9c31fad9472f30148a22e7b31`. Pozostale sha256 kandydatow bez zmian.
- **Wynik (uzupelnione po przebiegu; pelne tabele w `docs/wyniki/e006-final.md`, surowe dane w `artifacts/e006/`):** bramka b po nowej definicji: nosuper64 i nosuper128 0 nieosiagalnych; granica promptu po poprawce metryki 0,0% dla def64 i nosuper64. Osie na zbiorze rozwojowym wzgledem data1g64: Hermes 7% -0,01% (odrzucony; agent_dev_hermes +7,6%, przyklad wywolania 23 -> 13 tokenow), Hermes 15% -0,34% (odrzucony, zachowany jako 64k-agent; agent_dev_hermes +9,2%, EN -0,81%, kod -0,60%), superwordy 3/8 +0,172% i 1/2 +0,174% (remis miedzy soba, wybrane 1/2 wg reguly "od najwiekszego"), recykling +0,012% (na sw12 +0,01%), kombinacja `rec_sw12_64` +0,19% [+0,16; +0,22]. Determinizm: data1g64 i `sw12_64`+recykling zbudowane dwa razy, ten sam sha256. Rodzina 64k -> 96k -> 128k z prefiksem ID i bramkami OK; 128k lancuchowy = bezposredni, o 0,13% gorszy od osobnego 128k tego samego przepisu i o 0,09-0,10% od `nested128_1g` z E-004. Pomiar koncowy (jeden raz, `artifacts/e006/final.md`): 64k vs data1g64 +0,16% [+0,14; +0,19] wygrana (agent_hermes_final -0,19% przegrana); 64k-agent vs data1g64 -0,29% przegrana na wazonym, +3,37% [+3,24; +3,50] wygrana na agencie; 128k lancuchowy vs nested128_1g -0,10% przegrana; 128k osobny +0,03% [+0,02; +0,05] wygrana; regula 128k: 64k -> 128k +8,92% [+8,79; +9,06] oplaca sie przy kazdym d_model.
- **Ograniczenia:** jedna probka i jedno ziarno na wariant; zyski osi rzedu 0,2%; kompresja nie jest jakoscia modelu (E-005: bez superwordow BPB -4,0%, def128 +3,5% gorszy od def64, wiec 3/8 i 1/2 przemawia przeciw wynikowi modelowemu); rozlacznosc z cudzymi korpusami tylko po nazwach plikow i id; kod Python z 2023-2024; determinizm tylko dla 64k; render Hermes to propozycja.
- **Wniosek:** wg zamrozonej reguly kompresji 64k = domyslny przepis z superwordami 1/2 i recyklingiem (wygrana statystyczna, praktycznie remis), rodzina zagniezdzona lancuchowo kosztuje 0,1-0,13% kompresji; 128k oplaca sie przy kazdym d_model z zakresu, 96k przy 2560 i 3072; 64k-agent to wariant do decyzji zespolu (+3,4% na agencie, -0,3% wazonego); wybor 1/2 superwordow wymaga potwierdzenia na modelu (E-005 przeciw).

## E-007: A/B na modelu 30M, superwordy a BPB (v0.1-64k, L_nl, P42, P42ns)

- **Data:** 2026-12-08
- **Hipoteza i progi:** superwordy (P42) nie pogarszaja BPB modelu wzgledem bliznaka bez superwordow (P42ns); kontrola rownych krokow oddziela efekt tokenizera od efektu liczby krokow. Prog praktyczny 0,5% wazonego BPB (`model_ab/analyze.py`). Plan: `docs/e007-plan-modele.md`.
- **Konfiguracja:** modele 30M, rowne bajty, 3 ziarna, ta sama receptura; ramiona v0.1-64k (7681a765), L_nl (2bd3fd60), P42 (8faa6ea4), P42ns (20ca11a6) oraz kontrole rownych krokow ours-nosuper64-eqsteps i P42ns-eqsteps; 4x A100 PCIe 40 GB, ok. 2 h, ok. 6,1 USD; galaz `feat/e007-model-ab`. Pierwsze uruchomienie padlo na SIGPIPE w `run_all.sh`, poprawka "fix(model_ab): read GPU memory without head pipe".
- **Wynik:** pelne tabele w `docs/wyniki/e007-wyniki.md`, surowe dane `artifacts/e007-results/` (tgz sha256 d6041858fee0cc7446343dacf1517c052bc7f04473d388732e2714c36418a716). Wazone BPB: P42ns 1,2129; ours-nosuper64-eqsteps 1,2338; P42ns-eqsteps 1,2350; L_nl 1,2581; P42 1,2621; v0.1-64k 1,2641. P42ns vs P42: -3,89% przy rownych bajtach, -2,15% przy rownych krokach (ziarna -0,016/-0,025/-0,041 BPB). ours-nosuper64-eqsteps vs v0.1-64k ok. -2,4%. L_nl, P42, v0.1-64k nieodroznialne (PL BPB 1,3846/1,3850/1,3872; P42 vs L_nl na PL +0,0003 [-0,0007; +0,0014]; L_nl lepszy o 0,31% wazonego we wszystkich ziarnach). P42ns-eqsteps vs ours-nosuper64-eqsteps: 1,2350 vs 1,2338. Rowne bajty, receptura i rowne kroki: OK.
- **Ograniczenia:** modele 30M i ok. 330 M tokenow, nie 4B; domeny PL, EN, kod, math, agent (bez EU, CHAT, NOTATION, gdzie v0.2 zyskuje kompresje); 3 ziarna; bootstrap losuje dokumenty ewaluacyjne, nie ziarna treningu, wiec przedzialy nie obejmuja zmiennosci miedzy ziarnami; tylko BPB, bez zadan koncowych.
- **Wniosek:** na tej skali superwordy kosztuja BPB (ok. 2% przy rownych krokach, czysty efekt tokenizera), a lepsza kompresja PL nie dala lepszego BPB na PL; udzial jezykow nie rusza BPB. Czy tak jest przy wiekszej skali, pozostaje otwarte. Do decyzji (czwartek): kryterium wyboru, kompresja czy BPB modelu.

## E-008 i E-008b: skala 125M, kara za superwordy i pelne porownanie czterech tokenizerow

- **Data:** 2026-12-08/09
- **Hipoteza i progi:** kara za superwordy zmierzona na 30M (E-007) maleje przy modelu 125M; prog praktyczny 0,5% wazonego BPB (`model_ab/analyze.py`). Plan: `docs/e008-plan-modele.md`.
- **Konfiguracja:** model 125M (d_model 768, 12 warstw, LR 6e-4), 2 ziarna, rowne bajty, ta sama receptura. E-008: P42, P42ns, P42ns-eqsteps, 2x A100 PCIe 40 GB, 1,313 USD/h, ok. 9,5 USD. E-008b: v0.1-64k i L_nl na tym samym korpusie, osobny pod, ok. 6,4 USD. Budzet korpusu zmniejszony z 4,4e9 do 4,0e9 B (pula kodu 1 007 664 622 B przy wymaganych 1,1e9, NIEDOBOR); straznik kosztu E-008 podniesiony z 16 do 20 USD; pierwsza runda E-008b zatrzymana przez straznik (limit 9 USD) przy kroku ok. 5300 z 7100 i wznowiona z `ckpt.pt` (limit 12 USD, przestoj ok. 15 min), wiec v0.1-64k s1 i L_nl s1 nie mialy nieprzerwanego treningu. Benchmarki zadaniowe (19 zadan) na podach po treningu, fp32, ok. 15 min GPU na pod.
- **Wynik:** pelne tabele w `docs/wyniki/e008-wyniki.md`, surowe dane `artifacts/e008-results/` i `artifacts/e008b-results/`. Wazone BPB: P42ns 1,0215; P42ns-eqsteps 1,0330; P42 1,0468; v0.1-64k 1,0500; L_nl 1,0506. P42ns vs P42: -2,41% przy rownych bajtach, -1,31% przy rownych krokach (ziarna -0,0179 / -0,0096 BPB). Kara za superwordy maleje z 30M do 125M o ok. 40% (-3,89% -> -2,41%, -2,15% -> -1,31%), nie znika. P42 o 0,3% lepszy od v0.1-64k (w granicach rozrzutu ziaren); L_nl vs v0.1-64k +0,06% [-0,01; +0,13] (rownowazne). Benchmarki: trafnosc bez roznic (BRAK ROZNICY w 12-15 z 19 zadan na pare), `ce_choice` po stronie P42ns nad v0.1-64k w 13 z 19 zadan, LAMBADA to artefakt metryki.
- **Ograniczenia:** 2 ziarna; modele 125M blisko losowosci w wielu zadaniach; polskie zbiory zadaniowe w wiekszosci to tlumaczenia; porownanie miedzy podami na identycznym korpusie i recepturze, bez wspolnej analizy; wznowienie z checkpointu w E-008b; skala modelu i liczby tokenow zmienia sie razem wzgledem E-007; bez domen EU, CHAT, NOTATION i bez modelu 4B.
- **Wniosek:** P42ns najlepszy w BPB na 125M; P42 w praktyce rowny v0.1-64k; L_nl rowny v0.1-64k. Czy kara za superwordy zanika przy wiekszej skali, pozostaje otwarte.

## E-009: modele 30M, P42sb i P42sc wzgledem P42

- **Data:** 2026-12-10 (wpis spisany 2026-12-30 z surowych plikow i zapisu rozmowy)
- **Hipoteza i progi:** podmiana pre-tokenizera na preset llama.cpp `superbpe` (P42sb) nie zmienia BPB modelu; tokenizer bez superwordow (P42sc) sprawdzany wzgledem P42 przy rownych bajtach i rownych krokach. Prog praktyczny 0,5% wazonego BPB (`model_ab/analyze.py`). Osobnego planu nie bylo.
- **Konfiguracja:** 30M, 3 ziarna, rowne bajty 1 408 050 576 B, LR 1e-3; ramiona P42, P42sb, P42sc, P42sc-eqsteps; 4x A100 PCIe 40 GB, 2,583 USD/h, ok. 4,4 USD. Dario: nic powyzej 30M.
- **Wynik:** pelne tabele w `docs/wyniki/e009-wyniki.md`, surowe dane `artifacts/e009-run/e009_results.tgz`. Wazone BPB: P42sc 1,2116; P42sc-eqsteps 1,2347; P42sb 1,2597; P42 1,2604. P42sc vs P42: -3,88% przy rownych bajtach, -2,04% przy rownych krokach (ziarna -0,0094 / -0,0314 / -0,0361 BPB). P42sb vs P42: -0,06% [-0,15; +0,01].
- **Ograniczenia:** 30M, 3 ziarna, przedzialy bez zmiennosci miedzy ziarnami, bez EU/CHAT/NOTATION, bez ekstrapolacji na 4B; P42sc rozni sie od P42 takze pre-tokenizerem.
- **Wniosek:** P42sb rownowazny P42; P42sc daje lepszy model takze przy rownych krokach, kosztem kompresji.

## E-010: modele 30M, mniej superwordow (K0n, K3, K4) wzgledem P42sc

- **Data:** 2026-12-11 (wpis spisany 2026-12-30 z zapisu rozmowy; surowe pliki w /private/tmp przepadly)
- **Hipoteza i progi:** istnieje punkt posredni z superwordami, ktorego BPB 30M nie jest gorsze od P42sc o wiecej niz rozrzut ziaren (plan v0.3: "ok. 0,01").
- **Konfiguracja:** 30M, 3 ziarna, rowne bajty 1 408 050 576 B, LR 1e-3; P42sc (0 superwordow), K4 (3 840), K3 (7 936), K0n (16 128), bez ramion o rownych krokach; 4x A100 PCIe 40 GB, 2,17 USD/h, ok. 3,2 USD; wagi modeli nie pobrane.
- **Wynik:** pelne tabele w `docs/wyniki/e010-wyniki.md`. Wazone BPB: P42sc 1,2139 (rozstep ziaren 0,0254); K4 1,2348; K3 1,2496; K0n 1,2627. K gorsze od P42sc w kazdym ziarnie: +1,72%, +2,94%, +4,02%.
- **Ograniczenia:** roznica K4 (0,0209) mniejsza niz rozstep P42sc (0,0254); tylko 3 ziarna; brak kontroli rownych krokow wymaganej planem, wiec efekt dodatkowych krokow P42sc (w E-009 0,0232 BPB) nie jest rozdzielony; 30M, bez ekstrapolacji na 4B.
- **Wniosek:** K0n i K3 gorsze wyraznie ponad rozrzut; K4 gorszy, ale nierozstrzygajaco. Wg progu 0,01 nie przechodzi nikt, wg zmierzonego rozstepu K4 sie miesci. Do decyzji: A bez superwordow albo B ok. 1 000 superwordow (wtedy z ramieniem o rownych krokach).

## E-011: modele 30M, v0.3B (1024 superwordy) wzgledem P42sc przy rownych krokach

- **Data:** 2026-12-30 (wpis zapisany PRZED treningiem modeli)
- **Hipoteza i progi:** tokenizer z ok. 1000 superwordow (S1k) daje przy rownych krokach nizsze BPB 30M niz P42sc. Regula zamrozona w
  `docs/wyniki/e011-prereg.md`: S1k adoptujemy, gdy (BPB P42sc-eqsteps - BPB S1k) > 2 x blad standardowy roznicy (4 ziarna); inaczej zostaje P42sc.
- **Konfiguracja:** 30M, 4 ziarna, rowne bajty 1 408 050 576 B, LR 1e-3; ramiona P42sc, S1k, P42sc-eqsteps (A skrocone do krokow S1k). S1k = przepis K4
  z `--base-vocab 64256`, dane identyczne z K4. 4x RTX 3090 na koncie vast Fabryki, budzet ograniczony saldem 2,14 USD (limit zlecenia 6 USD).
- **Odstepstwa:** pierwsza proba (4x RTX 3090) przerwana przez straznika kosztu, ktory liczyl prognoze z kroku 0 (poprawka w `model_ab/status.py`);
  druga na 2x RTX 3090, ziarna: 3 dla S1k i P42sc-eqsteps, 2 dla P42sc (saldo konta). Koszt razem 1,93 USD, instancje zniszczone.
- **Wynik:** pelne tabele w `docs/wyniki/e011-wyniki.md`. Wazone BPB: P42sc 1,2119; S1k 1,2218; P42sc-eqsteps 1,2266. S1k - P42sc-eqsteps
  -0,0048, 2 x SE = 0,0086.
- **Ograniczenia:** 30M, 2-3 ziarna, tylko BPB; A i B roznia sie tez pre-tokenizerem; S1k bez OOD i parity.
- **Wniosek:** wg reguly zostaje P42sc (bez superwordow).
