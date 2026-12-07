# E-002 (szkic): walidacja na publicznych zestawach i werdykt reguly z PROGI.md

Status: szkic z 2026-12-07. Jedno ziarno, pilot 300 MB, tylko publiczne zestawy testowe.
Surowe dane: `artifacts/e002/` (nie w gicie): `per_doc.csv` (wszystkie 5 tokenizerow), `v9d.csv`,
`wazone-*.md/json`, `werdykty.json`, skrypt `werdykt.py`.

## 1. Walidacja: czy odtwarzamy zestawy testowe Slayer v8 (v9d)

Tokenizer v9d ("Slayer v8 64k", plik `slayer-v8-64k/tokenizer.json`) zmierzony naszym `tokenizer-eval`
na naszych 7 zestawach (23 500 dok., `data/raw/test/*.jsonl`). Liczby autora pochodza z README
(sekcja "Wyniki: bajty na token"): pierwsza tabela to "calosc plikow testowych", druga to
"probka 1 500 dokumentow z pliku" (tylko polski).

| zestaw | nasze, calosc | README, calosc | roznica | nasze, pierwsze 1500 dok. | README, 1500 dok. | roznica |
|---|---:|---:|---:|---:|---:|---:|
| Dziennik Ustaw | 4,150 | 4,150 | -0,01% | 4,123 | 4,12 | +0,08% |
| PDF-y edukacyjne | 4,432 | 4,433 | -0,01% | 4,450 | 4,45 | -0,01% |
| polski web (FineWeb-2) | 4,790 | 4,790 | -0,01% | 4,862 | 4,86 | +0,04% |
| Wolne Lektury | 3,986 | 3,986 | +0,01% | 3,986 | 3,99 | -0,09% |
| angielski FineWeb-Edu | 5,113 | 5,113 | +0,01% | 5,158 | brak | - |
| matematyka FineMath | 3,843 | 3,844 | -0,01% | 3,822 | brak | - |
| kod Python | 3,974 | brak | - | 3,980 | brak | - |

Cytaty z README: "polski: Dziennik Ustaw | **4,150** | 4,032" (tabela "Wzgledem SlayerTok v7", calosc plikow),
"angielski: FineWeb-Edu | **5,113**", "matematyka: FineMath | **3,844**"; w tabeli "Wzgledem innych
tokenizerow" (probka 1 500 dok.): "polski: web | **4,86**", "polski: Dziennik Ustaw | **4,12**".
README nie podaje wyniku samego Pythona (jego "kod (10 jezykow)" = 3,70 nie jest porownywalny).

**Wniosek:** nasza procedura doboru dokumentow odtwarza jego zestawy z dokladnoscia do 0,01% na calych
plikach (wszystkie 6 porownywalnych zestawow) i do 0,09% na probce 1 500 dok. (zaokraglenia w README).
Roznica jest o dwa rzedy wielkosci ponizej progu 0,5%, wiec zestawy sa praktycznie identyczne
(ta sama rewizja, ten sam plik, ten sam seed 7 tasowania grup wierszy).

## 2. Wagi publiczne

Pliki: `configs/wagi/publiczne-rowne.json`, `publiczne-kod-mocny.json`, `publiczne-pl-mocny.json`
(status "przyklad", nie decyzja zespolu). Grupy: pl (4 zestawy po rowno), en, math, kod = tylko
`code_python`. **Brak grupy agent** (nie mamy publicznego zestawu).

| zestaw wag | pl | en | matematyka | kod (Python) | uwagi |
|---|---:|---:|---:|---:|---|
| publiczne-rowne | 25% | 25% | 25% | 25% | wszystkie grupy po rowno |
| publiczne-kod-mocny | 27,8% | 22,2% | 5,6% | 44,4% | proporcje 40/25/20/5 z `kod-mocny.json` bez agenta, po normalizacji |
| publiczne-pl-mocny | 50% | 20% | 10% | 20% | nacisk na polski |

Co `weighted.py` robi z brakami (sprawdzone w kodzie i testem):
- domena z waga > 0, ktorej nie ma w wynikach jakiegos tokenizera: **blad** (`ValueError`), nie ciche pominiecie;
- domena w wynikach, ktorej nie ma w pliku wag: ostrzezenie, waga 0;
- domena z waga > 0 bez grupy: blad; domena w dwoch grupach: blad;
- **brak renormalizacji w stylu "usun brakujaca grupe po cichu"**: wagi sa normalizowane do sumy 1 tylko po odrzuceniu domen z waga 0.
- Jedyna luka: grupa wymieniajaca domeny spoza `wagi` albo z waga 0 (np. literowka) byla ignorowana bez slowa.
  Poprawione: nowa funkcja `ostrzezenia_grup` dodaje ostrzezenie (nieznane domeny, domeny z waga 0, grupa bez
  zadnej aktywnej domeny). Testy w `tests/test_weighted.py` (3 nowe).

## 3. Wyniki wazone (baza: v64k, nasz zwykly BPE 64k)

Agregacja (a) = srednia wazona B/tok, (b) = tokeny na bajt (1/koszt). Wzgledny = do v64k. Przedzialy
bootstrapu po dokumentach (2000 prob) sa bardzo waskie (+-0,05 p.p.), bo zestawy sa duze; nie obejmuja
niepewnosci wyboru wag ani jednego ziarna treningu.

| wagi | tokenizer | (a) B/tok | (a) wzgl. | (b) B/tok | (b) wzgl. | (b) bootstrap 95% | miejsce (b) |
|---|---|---:|---:|---:|---:|---|---:|
| rowne | v9d | 4,318 | 1,059 | 4,260 | 1,057 | [+5,61; +5,82] % | 1 |
| rowne | v128k | 4,287 | 1,052 | 4,227 | 1,049 | [+4,86; +4,96] % | 2 |
| rowne | v100k | 4,220 | 1,035 | 4,165 | 1,033 | [+3,31; +3,39] % | 3 |
| rowne | v64k | 4,077 | 1,000 | 4,030 | 1,000 | baza | 4 |
| rowne | v32k | 3,802 | 0,933 | 3,765 | 0,934 | [-6,62; -6,52] % | 5 |
| kod-mocny | v128k | 4,379 | 1,054 | 4,343 | 1,053 | [+5,24; +5,33] % | 1 |
| kod-mocny | v100k | 4,307 | 1,037 | 4,273 | 1,036 | [+3,56; +3,63] % | 2 |
| kod-mocny | v9d | 4,321 | 1,040 | 4,272 | 1,036 | [+3,47; +3,64] % | 3 |
| kod-mocny | v64k | 4,154 | 1,000 | 4,125 | 1,000 | baza | 4 |
| kod-mocny | v32k | 3,866 | 0,931 | 3,842 | 0,931 | [-6,91; -6,81] % | 5 |
| pl-mocny | v128k | 4,453 | 1,063 | 4,406 | 1,061 | [+6,08; +6,17] % | 1 |
| pl-mocny | v9d | 4,372 | 1,044 | 4,325 | 1,042 | [+4,09; +4,23] % | 2 |
| pl-mocny | v100k | 4,366 | 1,043 | 4,324 | 1,041 | [+4,11; +4,17] % | 3 |
| pl-mocny | v64k | 4,187 | 1,000 | 4,152 | 1,000 | baza | 4 |
| pl-mocny | v32k | 3,860 | 0,922 | 3,832 | 0,923 | [-7,76; -7,67] % | 5 |

Per domena (B/tok, wzgledne do v64k; z `wazone-*.json`):

| zestaw | v32k | v64k | v100k | v128k | v9d |
|---|---:|---:|---:|---:|---:|
| pl_finepdfs_edu | 3,960 | 4,397 | 4,656 | 4,785 | 4,432 (1,008) |
| pl_fineweb2_late | 4,160 | 4,657 | 4,955 | 5,107 | 4,790 (1,029) |
| pl_wolne_lektury | 3,509 | 3,864 | 4,084 | 4,207 | 3,986 (1,032) |
| pl_dziennik_ustaw | 3,706 | 4,081 | 4,264 | 4,343 | 4,150 (1,017) |
| en_fineweb_edu | 4,332 | 4,622 | 4,763 | 4,826 | 5,113 (1,106) |
| math_finemath | 3,324 | 3,495 | 3,572 | 3,605 | 3,843 (1,100) |
| code_python | 3,720 | 3,942 | 4,056 | 4,109 | 3,974 (1,008) |

Odpornosc na wybor wag (Dirichlet po 4 grupach en/kod/math/pl, 10 000 losowan, alfa 1): pierwszy wg (b)
jest v9d w 60,0% losowan i v128k w 40,0%; v100k, v64k, v32k w 0%. Wynik jest taki sam dla trzech plikow wag,
bo Dirichlet losuje udzialy grup, a wagi wewnatrz grup sa w kazdym pliku jednakowe (pl = 4 po rowno).
**Ranking miejsc 1-2 (v9d vs v128k) jest nieodporny na wybor wag**: o zwyciezcy decyduje, ile waza
angielski i matematyka (v9d +10% tam dzieki superwordom) wobec polskiego (v128k lepszy o 5-9%).
Wszystkie tokenizery 64k+ sa lepsze od bazy v64k w 100% losowan.

## 4. Werdykt reguly z PROGI.md

Regula: wiekszy slownik splaca sie, gdy przyrost (b) tokeny/bajt na podwojenie slownika przekracza X,
X = 3,9% (d_model 2560) do 6,2% (d_model 4096). Przyrost 64k->100k przeliczony na podwojenie:
(wynik_100k / wynik_64k)^(1/log2(100/64)) - 1 (log2(100/64) = 0,644). Przedzial: bootstrap po dokumentach,
2000 prob. Werdykt: "powyzej" gdy dolna granica przedzialu > 6,2%, "ponizej" gdy gorna < 3,9%, inaczej
"w zakresie = nie rozstrzygniete".

| wagi | przejscie | przyrost calosciowy | na podwojenie | przedzial 95% | werdykt |
|---|---|---:|---:|---|---|
| rowne | 64k -> 128k | +4,91% | +4,91% | [+4,85; +4,96] | w zakresie, nie rozstrzygniete |
| rowne | 64k -> 100k | +3,35% | +5,25% | [+5,19; +5,31] | w zakresie, nie rozstrzygniete |
| kod-mocny | 64k -> 128k | +5,28% | +5,28% | [+5,23; +5,33] | w zakresie, nie rozstrzygniete |
| kod-mocny | 64k -> 100k | +3,59% | +5,63% | [+5,58; +5,69] | w zakresie, nie rozstrzygniete |
| pl-mocny | 64k -> 128k | +6,13% | +6,13% | [+6,08; +6,17] | w zakresie, nie rozstrzygniete (tuz pod 6,2) |
| pl-mocny | 64k -> 100k | +4,14% | +6,50% | [+6,45; +6,55] | **powyzej zakresu** |

Jak czytac: przy ustalonym d_model rozstrzygniecie zalezy od progu X. Dla d_model 2560 (X = 3,9%) i 3072
(X = 4,7%) wszystkie szesc przyrostow jest powyzej progu (najslabszy: rowne/128k, 4,91%, dolna granica 4,85%).
Dla 4096 (X = 6,2%) wszystkie sa ponizej progu poza pl-mocny/100k (6,50%). Bez d_model od zespolu werdykt
ogolny to "nie rozstrzygniete". Waski przedzial bootstrapu tego nie zmienia: niepewnosc dotyczy progu i wag, nie liczenia.

## 5. Ograniczenia

- Kod to tylko Python (jeden z 10 jezykow), brak grupy agent: wyniki "kod-mocny" nie sa tym samym co
  `kod-mocny.json` z 18 domenami. Python w naszych liczbach zyskuje 4,2% 64k->128k; inne jezyki moga zachowac sie inaczej.
- Pilot: tokenizery trenowane na ok. 300 MB, a v9d na ok. 2,4 GB. Rozmiar danych treningowych sam wplywa
  na wynik duzych slownikow (kierunku nie umiemy ocenic bez drugiego pilota na wiekszym korpusie).
- Jedno ziarno, jedno uruchomienie treningu. Bootstrap mierzy tylko dobor dokumentow testowych, nie zmiennosc treningu.
- v9d to inny przepis (56k zwyklych scalen + 8k superwordow + 256 tokenow strukturalnych + korpus z agentem, NFD),
  my mamy zwykle BPE. Porownanie v9d z naszymi to porownanie przepisow, nie samego rozmiaru slownika:
  jego przewaga w angielskim i matematyce (+10%) wynika glownie z superwordow, a w polskim ma tez wiekszy korpus.
- Nasz korpus treningowy jest wyciety z zestawow testowych po hashu i id (manifest: `dropped_as_in_test_by_hash_or_id`; 2 dok. w matematyce), ale nie skanowalismy nakladania 13-gramami jak autor v9d.
- To argument kosztowy (kompresja/koszt warstwy wyjsciowej), nie jakosciowy; o jakosci modelu rozstrzyga A/B na modelach.
- Wagi sa przykladowe (status "przyklad"), nie zatwierdzone.
