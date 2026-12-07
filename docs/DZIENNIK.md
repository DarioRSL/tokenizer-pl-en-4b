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
- **Hipoteza i progi:** B/tok (bajty UTF-8 na token) rosnie z V wolniej niz prog zwrotu. Z `docs/rodzina-modeli.md` i `PROGI.md`: dla modelu 4.2B (d_model 3072, embeddingi tied) 128k zwraca sie dopiero, gdy B/tok rosnie o wiecej niz ok. 4,7% na podwojenie slownika. PROGI.md ma status SZKIC (nie zamrozony), wiec 4,7% jest progiem z rachunku kosztu, nie zamrozonym progiem badania. Wynik "prawie 4,7%" zapisujemy wprost jako nierozstrzygniety.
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
  - pilot 300 MB (PL 105, EN 99, kod 75, math 21 MB). Wielki slownik jest przy takiej probce niedouczony w ogonie (nieuzyte 2,23% przy 128k), wiec przyrost 64k->128k jest raczej zanizony niz zawyzony; nie sprawdzono tego na wiekszej probce. Trening trwa 15-20 s, wiec powtorzenie na kilkukrotnie wiekszej probce jest tanie.
  - przedzialy ufnosci obejmuja tylko zmiennosc doboru dokumentow testowych (bootstrap po dokumentach). Nie obejmuja zmiennosci treningu (inna probka, inne ziarno), ktorej nie mierzylismy: jedna probka treningowa, jedno ziarno.
  - przyrost mieszanki zalezy od wag; uzyto wag probki treningowej, nie wag docelowych modelu. Wynik dla mieszanki jest tylko ilustracja.
  - zestawy testowe odtworzono wlasnym kodem wedlug opisu procedury; nie mamy wynikow harnessu slayerlabs, wiec nie porownalismy liczb dokumentow ani bajtow (nie ma tam pliku z wynikami). Dwie referencje harnessu byly zmienne (`finemath@main`, `refs/convert/parquet`): przypieto je do commitow z 2026-12-07 i dokumenty mogly sie zmienic.
  - tylko pretokenizer `o200k` (z `\p{M}` w klasach liter); nie porownano innych wzorcow. Kara NFD dla PL jest duza przy kazdym V, to osobny watek.
  - kod to wylacznie Python; matematyka to finemath-4plus (tekst z LaTeX-em); PL to cztery zestawy o roznej domenie (PDF-y edukacyjne, web, literatura, prawo), a trening mial PL z fineweb-2, finepdfs-edu i Wikipedii (bez literatury i prawa).
  - licencje: codeparrot nie ma licencji na karcie (wpis "do sprawdzenia"; w probce sa pliki GPL/AGPL/LGPL); warunki Common Crawl dla zbiorow FineWeb nie sprawdzone; to pilot na wlasne pomiary, nie wydanie danych.
  - ten sam B/tok nie mowi nic o jakosci modelu (rzadkie tokeny, KV-cache, optymalizator poza modelem kosztu).
- **Wniosek:** (1) Dla polskiego 128k jest powyzej progu 4,7% we wszystkich czterech zestawach (+6,4 do +9,7% na podwojenie 64k->128k), wiec przy tekscie glownie polskim 128k sie splaca w 4.2B (koszt na bajt 0,968 wzgledem 64k). (2) Dla angielskiego (+4,4%), kodu (+4,2%) i matematyki (+3,1%) przyrost jest ponizej 4,7%, wiec 128k sie tam nie splaca (koszt 1,003 do 1,015), a 100k jest neutralne. (3) Dla mieszanki o udzialach probki (35/33/25/7) przyrost 64k->128k to +5,5%, czyli o 0,8 punktu procentowego powyzej progu, a koszt 0,992 vs 0,989 dla 100k: roznica miedzy 100k i 128k jest ponizej 1%, w granicach tego, czego pilot (jedna probka, jedno ziarno, mieszanka bez wag docelowych) nie rozstrzyga. Pilot nie rozstrzyga wiec 100k vs 128k dla mieszanki; rozstrzyga, ze 32k jest wyraznie gorsze (1,053) i ze wynik zalezy od udzialu polskiego w danych docelowych. Co dalej: wpisac wagi docelowe do `tokenizer-weighted`, powtorzyc E-001 na wiekszej probce (kilka ziaren) i dopiero wtedy wybrac miedzy 100k a 128k.
