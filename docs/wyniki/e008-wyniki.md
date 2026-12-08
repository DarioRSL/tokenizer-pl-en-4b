# E-008 i E-008b: skala 125M, kara za superwordy i pelne porownanie czterech tokenizerow

Data przebiegow: 2026-12-08/09. Surowe dane: `artifacts/e008-results/` (E-008) i `artifacts/e008b-results/` (E-008b): `analyze.md`, `analyze.json`,
`e005-wyniki.tgz` (logi i `results.json` per przebieg), `bench-results.tgz` i `bench-results/` (benchmarki zadaniowe). Zbiorcze benchmarki wszystkich czterech
ramion: `artifacts/bench-all/` (pary `*_vs_*.md`, `summary_acc.md`). Zbiory benchmarkow: `artifacts/bench-data/manifest.json`. Plan E-008: `docs/e008-plan-modele.md`.
Poprzednik na modelu 30M: `docs/wyniki/e007-wyniki.md`.

## Wniosek w czterech zdaniach

Na modelu 125M tokenizer bez superwordow (P42ns) jest najlepszy pod wzgledem BPB: -2,41% wzgledem P42 przy rownych bajtach i -1,31% przy rownej liczbie krokow
(czysty efekt tokenizera). Kara za superwordy maleje z rozmiarem modelu o ok. 40% (30M: -3,89% i -2,15%), ale nie znika. P42 (z superwordami) daje wazone BPB
o 0,3% nizsze niz v0.1-64k, czyli w praktyce tyle samo (roznica w granicach rozrzutu miedzy ziarnami), a L_nl jest rownowazny v0.1-64k (+0,06%, przedzial w +-0,5%).
Benchmarki zadaniowe nie rozrozniaja tokenizerow pod wzgledem trafnosci (modele 125M sa blisko losowosci), a w mierze ciaglej `ce_choice` przewaga P42ns
nad v0.1-64k jest widoczna w czesci zadan.

## Cel

1. Sprawdzic, czy kara za superwordy zmierzona w E-007 (30M) maleje, rosnie czy znika przy modelu okolo 4x wiekszym w ciele (125M). Te same dwa tokenizery: P42
   (z superwordami) i P42ns (jego bliznak bez superwordow) plus kontrola rownych krokow (P42ns-eqsteps).
2. Zrobic pelne porownanie czterech tokenizerow na 125M na identycznym korpusie i identycznej recepturze: P42, P42ns, v0.1-64k i L_nl. Trzeci i czwarty (E-008b) to
   para odniesienia z E-007, ktora przy 30M byla nieodroznialna od P42.

## Uklad

- Model `125m` (GPT-2-small-like, RMSNorm, RoPE, SwiGLU, tied embeddings, d_model 768, 12 warstw, 12 glow, d_ff 2048, cialo 84,95 M, razem 135,29 M z embeddingami 64k),
  ctx 2048, 131 072 tokenow na krok, LR 6e-4 bez pilota. Ta sama receptura u wszystkich ramion; `analyze.py` odrzuca mieszanie receptur.
- Dwa ziarna na ramie (1 i 2). Rowne bajty treningowe: wszystkie ramiona widza ten sam tekst (`bytes_consumed_sha256` identyczny we wszystkich przebiegach,
  `622c7e9a...`; manifest korpusu `cfa1d86a` wspolny dla E-008 i E-008b, wg zapisu przebiegu). Kontrole z `analyze.md`: rownosc bajtow OK, receptura identyczna OK,
  kontrola rownych krokow wzgledem partnera OK (E-008). W E-008b te same kontrole receptury i rownosci bajtow: OK.
- E-008 (P42, P42ns, P42ns-eqsteps; 6 przebiegow): 2x A100 PCIe 40 GB, 1,313 USD/h, koszt ok. 9,5 USD.
- E-008b (v0.1-64k, L_nl; 4 przebiegi): osobny pod tego samego typu, ok. 6,4 USD.
- Ramiona (sha tokenizera): P42 (8faa6ea4), P42ns (20ca11a6), v0.1-64k (7681a765), L_nl (2bd3fd60).
- Eval: te same pliki co w E-007 (3 MB na domene), wiec BPB 30M i 125M sa porownywalne na tym samym tekscie.

### Odstepstwa od planu i przebiegu (do wiadomosci przy czytaniu wynikow)

- **Budzet korpusu zmniejszony z 4,4e9 do 4,0e9 B.** Pula kodu po filtrach miala 1 007 664 622 B przy wymaganych 1,1e9 (NIEDOBOR), a kod to 25% mieszanki.
  Budzet zmniejszony jak przewidywal plan na wypadek NIEDOBORU (patrz `docs/e008-plan-modele.md`, sekcja "Zmiany wzgledem planu"). Skutek: P42 = 7221 krokow (946,5 M tokenow),
  P42ns = 7992 kroki (1047,5 M tokenow) zamiast 7860 i 8722 zaplanowanych.
- **Straznik kosztu E-008 podniesiony w trakcie z 16 do 20 USD**, bo chwilowa projekcja kosztu skakala przy spadkach przepustowosci.
- **E-008b: wznowienie z checkpointu.** Pierwsza runda zostala zatrzymana przez straznika kosztu (limit 9 USD, chwilowa projekcja 9,38) przy kroku ok. 5300 z 7100,
  wznowiona z `ckpt.pt` z limitem 12 USD; przestoj ok. 15 min. **Dla v0.1-64k s1 i L_nl s1 trening nie byl wiec nieprzerwany** (odstepstwo od planu; wplyw na wynik
  nie jest mierzony osobno).
- Benchmarki zadaniowe uruchomione na podach po treningu, fp32, ok. 15 min GPU na pod. Wagi `final.pt` pobrane lokalnie (sha256 zgodne) do
  `artifacts/e008-results/weights` i `artifacts/e008b-results/weights` (poza gitem).

## Wyniki: BPB per domena

Srednia po 2 ziarnach, w nawiasie rozstep miedzy ziarnami. Wazone = profil `publiczne-rowne`, agent osobno (nie wchodzi do wazonego). Nizej = lepiej.
Wszystkie ramiona rowne bajty, poza P42ns-eqsteps (rowne kroki wzgledem P42).

| tokenizer | podzbior | kroki | B/tok | calosc (wazone) | PL | EN | kod | math |
|---|---|---|---|---|---|---|---|---|
| P42ns | E-008 | 7992 | 3,819 | 1,0215 (0,0026) | 1,1342 (0,0027) | 1,1945 (0,0024) | 0,6807 (0,0025) | 1,0767 (0,0027) |
| P42ns-eqsteps | E-008 | 7221 | 3,819 | 1,0330 (0,0026) | 1,1474 (0,0014) | 1,2057 (0,0034) | 0,6910 (0,0029) | 1,0879 (0,0028) |
| P42 | E-008 | 7221 | 4,226 | 1,0468 (0,0057) | 1,1583 (0,0043) | 1,2236 (0,0051) | 0,6989 (0,0057) | 1,1062 (0,0076) |
| v0.1-64k | E-008b | 7096 | 4,300 | 1,0500 (0,0027) | 1,1610 (0,0013) | 1,2248 (0,0025) | 0,7086 (0,0020) | 1,1055 (0,0048) |
| L_nl | E-008b | 7252 | 4,208 | 1,0506 (0,0015) | 1,1619 (0,0006) | 1,2255 (0,0004) | 0,7052 (0,0033) | 1,1097 (0,0030) |

Domena agent (poza wazonym): P42ns 0,4024, P42ns-eqsteps 0,4169, P42 0,4051, v0.1-64k 0,4009, L_nl 0,4014; rozstepy 0,011-0,027 pokrywaja te roznice, wiec
wyniku na agencie nie interpretujemy.

Kolejnosc ramion wg wazonego BPB: P42ns < P42ns-eqsteps < P42 < v0.1-64k < L_nl. Z kontekstem rownym w bajtach (`eval_bytes_ctx.json`) wazone BPB rosna o 0,003-0,004
u wszystkich, kolejnosc bez zmian (zgodna: True w obu analizach).

## Kontrasty (roznica BPB a - b, ujemna = a lepszy)

Przedzialy 95% pochodza z bootstrapu po dokumentach ewaluacyjnych (te same indeksy dla obu modeli i wszystkich ziaren), nie opisuja zmiennosci miedzy ziarnami
(szczegolowo: `docs/wyniki/e007-wyniki.md`, sekcja "Czego przedzialy nie obejmuja"). Przy 2 ziarnach regule "ten sam znak w kazdym ziarnie" czytamy ostroznie.

| kontrast | roznica wazona [przedzial 95%] | wzglednie | PL | w ziarnach 1 / 2 | werdykt |
|---|---|---|---|---|---|
| P42ns vs P42 (rowne bajty, lacznie) | -0,0252 [-0,0261; -0,0244] | -2,41% [-2,49; -2,33] | -0,0240 | -0,0294 / -0,0211 | P42ns lepszy, praktycznie istotne (>= 0,5%) |
| P42ns-eqsteps vs P42 (rowne kroki, czysty efekt tokenizera) | -0,0138 [-0,0145; -0,0130] | -1,31% [-1,39; -1,24] | -0,0109 | -0,0179 / -0,0096 | P42ns lepszy, praktycznie istotne |
| P42ns vs P42ns-eqsteps (efekt dodatkowych krokow i danych) | -0,0115 [-0,0119; -0,0111] | -1,11% [-1,15; -1,08] | -0,0132 | -0,0115 / -0,0115 | dodatkowe kroki pomagaja |
| L_nl vs v0.1-64k (E-008b) | +0,0006 [-0,0001; +0,0013] | +0,06% [-0,01; +0,13] | +0,0009 | +0,00003 / +0,0012 | szum, rownowazne (przedzial w +-0,5%) |

Kontrast P42 vs v0.1-64k nie jest zarejestrowanym kontrastem analizy (ramiona z roznych podow, osobne uruchomienia `analyze.py`). Z tabeli wyzej: 1,0468 vs 1,0500,
czyli P42 ma o 0,30% nizsze wazone BPB. Roznica miedzy srednimi (0,0032) jest rzedu rozstepu miedzy ziarnami (0,0057 u P42), wiec czytamy to jako remis, zgodny
z E-007 (tam -0,16%, tez w granicach szumu). Wniosek bezpieczny: P42 i v0.1-64k sa pod wzgledem BPB nieodroznialne, z lekkim wskazaniem na P42.

Ziarna: efekt tokenizera przy rownych krokach to -0,0179 i -0,0096 BPB, czyli ok. -1,7% i -0,9% wazonego BPB P42; przy rownych bajtach -2,8% i -2,0%. Kierunek zgodny
w obu ziarnach, wielkosc niepewna (o ok. 1 punkt procentowy miedzy ziarnami).

## Skala: 30M (E-007) kontra 125M (E-008)

| efekt superwordow (P42ns lepszy od P42) | 30M, 3 ziarna | 125M, 2 ziarna | zmiana |
|---|---|---|---|
| rowne bajty (lacznie) | -3,89% | -2,41% | kara mniejsza o ok. 38% |
| rowne kroki (czysty efekt tokenizera) | -2,15% | -1,31% | kara mniejsza o ok. 39% |
| dodatkowe kroki i dane | -1,78% | -1,11% | mniejsza o ok. 38% |

Przy 4x wiekszym ciele modelu (30,4 M -> 85,0 M) i ok. 3x wiekszym budzecie tokenow (ok. 330 M -> ok. 950-1050 M) kara za superwordy maleje o ok. 40%, ale przedzialy
nadal leza wyraznie poza zerem i poza progiem praktycznym 0,5%. Ekstrapolacja do 4B z dwoch punktow nie jest uprawniona: dwie skale nie ustalaja trendu, a E-008 zmienia
jednoczesnie rozmiar modelu i liczbe tokenow. Wiemy tyle, ze na 125M kara jest mniejsza, ale nie zerowa.

## Benchmarki zadaniowe (19 zadan, zero-shot, log-prawdopodobienstwo)

Metodyka (pelny opis w docstringu `model_ab/bench_tasks.py`): kontekst i odpowiedz kodowane lacznie, A = log P(caly napis) - log P(kontekst), wiec ranking po A nie zalezy
od konwencji o tokenie granicznym. Metryki: `acc` (argmax A), `acc_byte` (argmax A na bajt odpowiedzi), `bpb_odp` (bity na bajt poprawnej odpowiedzi), `ce_choice`
(srednia entropia krzyzowa softmaxu po opcjach, nizej = lepiej). Regula werdyktu zadeklarowana z gory: roznica mniejsza niz rozrzut miedzy ziarnami = BRAK ROZNICY;
rozne znaki w parach ziaren albo przedzial bootstrapu (95%, po przykladach) obejmujacy 0 = NIEJEDNOZNACZNE; w pozostalych przypadkach ROZNICA.

**Zastrzezenie metodyczne.** `bpb_odp` i `acc_byte` nie sa w pelni neutralne miedzy P42 a P42ns: samodzielny kontekst konczy sie tokenem niosacym informacje, ze dalej nie
ma superwordu, wiec log P(kontekst) jest zanizony tylko u tokenizera z superwordami; przesuniecie ma nieznany znak i jest najwieksze przy krotkich odpowiedziach. `acc`
i `ce_choice` sa od tego wolne (staly czlon znosi sie miedzy opcjami). Dlatego glowna metryka ciagla to `ce_choice`, a `bpb_odp` czytamy ostroznie. LAMBADA (bity slowa
docelowego) jest nieneutralna dla tokenizerow z superwordami i w tabeli nizej to nie trafnosc, tylko wlasnie `bpb_odp` (nizej = lepiej).

### Trafnosc `acc`, srednia po 2 ziarnach (los w drugiej kolumnie; wiersz LAMBADA to bity slowa, nizej = lepiej)

| zadanie | los | v0.1-64k | L_nl | P42 | P42ns | P42ns-eqsteps |
|---|---|---|---|---|---|---|
| en_hellaswag | 0,25 | 0,260 | 0,257 | 0,255 | 0,257 | 0,255 |
| en_arc_easy | 0,25 | 0,373 | 0,378 | 0,376 | 0,384 | 0,386 |
| en_arc_challenge | 0,25 | 0,168 | 0,167 | 0,179 | 0,165 | 0,170 |
| en_piqa | 0,50 | 0,559 | 0,563 | 0,563 | 0,562 | 0,570 |
| en_lambada (bpb slowa) | n/d | 1,384 | 1,381 | 1,381 | 1,470 | 1,483 |
| pl_hellaswag | 0,25 | 0,270 | 0,271 | 0,279 | 0,276 | 0,275 |
| pl_arc_easy | 0,25 | 0,307 | 0,306 | 0,309 | 0,323 | 0,310 |
| pl_arc_challenge | 0,25 | 0,185 | 0,178 | 0,190 | 0,190 | 0,182 |
| pl_belebele | 0,25 | 0,277 | 0,297 | 0,279 | 0,286 | 0,287 |
| pl_mmlu | 0,25 | 0,242 | 0,240 | 0,246 | 0,245 | 0,241 |
| pl_piqa (n = 100) | 0,50 | 0,590 | 0,545 | 0,540 | 0,515 | 0,510 |
| code_bug_py | 0,50 | 0,497 | 0,512 | 0,546 | 0,512 | 0,506 |
| code_bug_js | 0,50 | 0,543 | 0,558 | 0,579 | 0,564 | 0,564 |
| code_bug_java | 0,50 | 0,546 | 0,549 | 0,555 | 0,570 | 0,549 |
| code_bug_cpp | 0,50 | 0,534 | 0,515 | 0,518 | 0,537 | 0,527 |
| code_bug_go | 0,50 | 0,488 | 0,527 | 0,500 | 0,509 | 0,488 |
| code_bug_rust | 0,50 | 0,534 | 0,552 | 0,534 | 0,546 | 0,521 |
| code_xsol_py | 0,25 | 0,332 | 0,351 | 0,348 | 0,351 | 0,345 |
| code_xsol_js | 0,25 | 0,317 | 0,329 | 0,302 | 0,323 | 0,326 |

### Werdykty par (liczba zadan z 19; BRAK = roznica mniejsza niz rozrzut ziaren, NIEJ. = niejednoznaczne, A/B = roznica wg reguly)

| para (A vs B) | metryka | A lepsze | B lepsze | brak roznicy | niejednoznaczne |
|---|---|---|---|---|---|
| P42ns vs v0.1-64k | acc | 1 | 2 | 13 | 3 |
| P42ns vs v0.1-64k | ce_choice | 13 | 0 | 2 | 4 |
| P42ns vs v0.1-64k | bpb_odp (ostroznie) | 14 | 1 | 4 | 0 |
| P42 vs v0.1-64k | acc | 2 | 0 | 12 | 5 |
| P42 vs v0.1-64k | ce_choice | 3 | 2 | 9 | 5 |
| P42 vs L_nl | acc | 1 | 1 | 13 | 4 |
| P42 vs L_nl | ce_choice | 3 | 1 | 9 | 6 |
| L_nl vs v0.1-64k | acc | 1 | 0 | 15 | 3 |
| L_nl vs v0.1-64k | ce_choice | 0 | 0 | 15 | 4 |

(Wiersze policzone z plikow `artifacts/bench-all/*_vs_*.md`; w `ce_choice` LAMBADA ma wartosc 0 i werdykt BRAK, bo nie ma w niej wyboru miedzy opcjami.)

Podsumowanie werdyktow:

- **Trafnosc (`acc`): bez roznic.** W kazdej parze zdecydowana wiekszosc zadan to BRAK ROZNICY (12-15 z 19). Pojedyncze wyjatki idą w obie strony: P42ns lepszy na `pl_arc_easy`
  (0,323 vs 0,307), v0.1-64k lepszy na `pl_piqa` (n = 100, bardzo szumne) i na LAMBADA.
- **`ce_choice`: przewaga P42ns nad v0.1-64k w 13 z 19 zadan** (kod: wszystkie 7 zadan `code_*` poza `code_bug_go`, plus `en_arc_easy`, `en_hellaswag`, `pl_arc_challenge`,
  `pl_arc_easy`, `pl_hellaswag`, `pl_mmlu`), ani jednego zadania na korzysc v0.1-64k. To spojne z przewaga P42ns w BPB, ale to miara ciagla przy wynikach blisko losowosci,
  nie przelozenie na lepsza trafnosc. P42 z superwordami ma `ce_choice` lepsze od v0.1-64k tylko w 3 zadaniach kodu, a gorsze w 2; L_nl i v0.1-64k sa nieodroznialne.
- **LAMBADA to artefakt metryki.** P42ns i P42ns-eqsteps maja gorsze bity slowa (1,470 i 1,483 wobec ok. 1,38 u tokenizerow z superwordami), a pary P42ns vs v0.1-64k wskazuja
  v0.1-64k jako lepszy zarowno w `acc`, jak i `bpb_odp`. Miara "bity slowa docelowego" zalezy od tego, jak tokenizer
  tnie koniec kontekstu i slowo (zastrzezenie metodyczne wyzej), wiec nie jest porownywalna miedzy tokenizerami z superwordami i bez nich. Nie interpretujemy tego jako przewagi modelu.

## Ograniczenia

- **Dwa ziarna na ramie.** Rozstep z dwoch ziaren to slaby szacunek rozrzutu; regule "ten sam znak w kazdym ziarnie" spelnia sie latwiej niz przy 3 ziarnach. Roznice
  rzedu 0,3-0,5% (P42 vs v0.1-64k, L_nl vs v0.1-64k) czytamy przez rozrzut miedzy ziarnami, nie przez waski przedzial bootstrapu.
- **Modele 125M sa blisko losowosci w wielu zadaniach** (ARC-Challenge, MMLU, Belebele, HellaSwag w EN i PL, kod `bug`). Roznice w `acc` rzedu 0,01 leza w szumie
  proby; zadanie `pl_piqa` ma tylko 100 przykladow.
- **Polskie zbiory zadaniowe to w wiekszosci tlumaczenia** (HellaSwag i ARC z `Eurolingua`, Global-MMLU z maszynowego tlumaczenia z czesciowa post-edycja; jakosc tlumaczen
  niezweryfikowana). Tylko `pl_belebele` (tlumaczenie ludzkie) i `pl_piqa` (pisane po polsku) pochodza z wiarygodniejszych zrodel. Rewizje i licencje w `artifacts/bench-data/manifest.json`;
  dla `Rowan/hellaswag` i `baber/piqa` karta HF nie podaje licencji.
- **Porownanie miedzy podami** (E-008 vs E-008b) opiera sie na identycznym korpusie i identycznej recepturze (ten sam `bytes_consumed_sha256`, ta sama architektura i LR),
  ale to osobne uruchomienia na osobnych instancjach; nie ma zarejestrowanego kontrastu P42 vs v0.1-64k z jednej analizy.
- **E-008b: wznowienie z checkpointu** dla v0.1-64k s1 i L_nl s1 (patrz wyzej), nie nieprzerwany trening.
- **Budzet korpusu 4,0e9 B zamiast 4,4e9 B**: skala modelu i skala tokenow zmieniaja sie razem w porownaniu z E-007, wiec nie rozdzielamy wplywu rozmiaru modelu od liczby tokenow.
- Domeny ewaluacji BPB: PL, EN, kod, math, agent. Nie testowano EU, CHAT ani NOTATION. Model 4B i zadania koncowe poza zakresem.
- Rozlacznosc zbiorow benchmarkowych z korpusem treningowym sprawdzona po id repo (0 trafien); tresci w crawlach nie da sie wykluczyc, jednakowo dla ramion.

## Wniosek

- **P42ns jest najlepszy w BPB** (wazone 1,0215): -2,41% wzgledem P42 przy rownych bajtach, -1,31% przy rownych krokach, we wszystkich domenach i obu ziarnach.
- **Kara za superwordy maleje z 30M do 125M o ok. 40%, ale nie znika.** Czy zanika przy 4B, ten przebieg nie rozstrzyga.
- **P42 jest rownowazny v0.1-64k** (BPB nizsze o 0,3%, w granicach rozrzutu ziaren); lepsza kompresja PL tokenizera P42 nie daje wyraznie lepszego BPB.
- **L_nl jest rownowazny v0.1-64k** (+0,06%, przedzial [-0,01; +0,13] w +-0,5%).
- Benchmarki zadaniowe nie zmieniaja obrazu: trafnosc bez roznic, `ce_choice` po stronie P42ns, LAMBADA to artefakt metryki.
- Do decyzji (kryterium wyboru: kompresja czy BPB modelu) ten wynik dodaje argument za BPB przy 125M, ale mniejszy niz przy 30M: dopiero pomiar na wiekszej skali
  rozstrzygnie, czy kara za superwordy zanika.
