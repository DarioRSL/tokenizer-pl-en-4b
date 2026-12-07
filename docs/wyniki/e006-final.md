# E-006: osie z sekcji 10-11, kandydaci koncowi i pomiar koncowy (tylko nasze warianty)

Regula i protokol: `docs/projekt-tokenizera.md` (sekcje 4, 8-11) i wpis E-006 w `docs/DZIENNIK.md` (zapisany przed treningiem; sha256 zbioru koncowego, wag i tokenizerow zapisane tam przed pomiarem). Zakres zawezony na polecenie Dario: mierzymy tylko nasze warianty wzgledem naszego punktu odniesienia `data1g64` (E-004); tokenizery spoza naszego repo nie sa w tym raporcie. Wszystkie liczby z wlasnych przebiegow, pliki w `artifacts/e006/` (poza gitem). Metoda jak w E-004: parowany bootstrap po dokumentach (2000 losowan, ziarno 20261207), wazone (b) tokeny na bajt, profil `publiczne-rowne` (zbior rozwojowy) i `final-rowne` (zbior koncowy), "poprawa" = zmiana wazonego B/tok (dodatnia = mniej tokenow na bajt).

## 1. Konfiguracja

- **Dane i tryb kodowania:** probka 2 z agentem, 1 GB (jak data1g64): PL 35 / EN 28 / kod 25 / agent 7 / matematyka 5; agent z renderem Hermes (glaive przepisane na `<tools>`, `<tool_call>`, `<tool_response>`, SWE-agent bez zmian): 7% (`train-2-1000-agent-h7`) i 15% (`...-h15`: PL 35 / EN 24 / kod 21 / agent 15 / matematyka 5; faktyczne udzialy 35,0 / 24,0 / 21,0 / 15,0 / 5,0 po dobraniu 36 MB SWE z pliku `data/train-00001-of-00012.parquet`, bo pula grup probki 2 miala tylko ok. 39 MB). Pomiary: napisy tokenow specjalnych liczone jak zwykly tekst (`--literal-specials`).
- **Warianty 64k:** baza = `data1g64`. Superwordy 3/8 (`--base-vocab 40960`) i 1/2 (`--base-vocab 32768`), recykling martwych tokenow (`tokenizer-recycle`, uzycie liczone na `train-1-300-agent`, probka 1, rozlaczna z korpusem etapu 2, `--min-count 1`), Hermes 7% i 15%.
- **Zbior rozwojowy:** 7 zestawow `data/raw/test/*.jsonl`; agent (poza regula, "te same zrodla co trening"): `agent_dev` (render natywny, 706 dok.) i `agent_dev_hermes` (ten sam zbior w renderze Hermes, 681 dok.; 40 dok. glaive wycieto jako obecne doslownie w plikach treningowych Hermes).
- **Narzedzia zmienione/dodane (testy `uv run pytest`: 174 zaliczone, 4 pominiete):** `gates.py` (nowa definicja bramki b), `fetch_data.py` (render Hermes, `--agent-render`, `--sample-tag`, dobieranie brakow z innych plikow `Source.topup_paths`), `evaluate.py` (`--literal-specials`), `final_set.py` (zbior koncowy).

## 2. Diagnozy

**1a. Bramka b (tokeny nieosiagalne) przy wariancie bez superwordow.** Tokeny ` I'` i ` you'` nie powstaja z kodowania wlasnych bajtow, bo regex trzyma ` I'm` w jednym kawalku, ale powstaja w kontekstach ` I'M`, ` I'VE`, ` you'D`. W prawdziwym korpusie sa **skrajnie rzadkie, nie nieuzywane**: 0 wystapien w pierwszych 50 MB EN treningu, a w calym 1 GB probki 2 jest 7 linii z takim kontekstem i po zakodowaniu nosuper64 daje to 5 wystapien ` I'` i 0 ` you'`. Definicja z "duzej probki" nic by nie zmienila, wiec nowa definicja (odstepstwo od przykladu z zadania, zapisane w dzienniku przed treningiem) to: token jest nieosiagalny, gdy nie powstaje ani z wlasnych bajtow, ani w kodowaniu `token+s`/`s+token` dla znakow ASCII, nowej linii, tabulacji i kilku polskich liter (`CONTEXT_STRINGS`, bez dobierania pod konkretne tokeny); takie tokeny raportujemy w polu `context_only`. Przelicznik: **nosuper64: 0 nieosiagalnych (2 tylko w kontekscie), nosuper128: 0 (2)** (przed zmiana 2 i 2). Wyniki: `artifacts/e006/gates_diag/`, test `tests/test_gates.py`. Wariant bez superwordow przechodzi wiec bramke b, ale i tak przegrywa regule (-12,8% w E-004).

**1b. Granica promptu.** Rozjazd kodowania "prefiks + reszta" kontra calosc dla wariantu B (podzial po nowej linii) wynikal z artefaktu metryki: rozcinany byl token ciagu bialych znakow z nowa linia (`\n\n`, `\r\n\r\n`, `\n\t\n`), kodowany przez regex bazy jako jeden kawalek. Przyklady dla def64 (przed podzialem | po podziale, token calosci przez podzial):

| domena | przed | po | token calosci |
|---|---|---|---|
| kod Python | `...apps.cms import models\n` | `\n\nclass PageTestCase(TestCase)` | `\n\n\n` |
| matematyka | `...three-dimensional object.\n` | `\nGather your math cubes and vi` | `\n\n` |
| PL finepdfs | `...Jan Kanty Lorek CM.\n` | `\nZ Sandomierza Ksiadz Rektor p` | `\n\n` |
| PL Wolne Lektury | `Charles Guerin\n` | `\n(Bursztyn, zyto dojrzale...)` | `\n\n` |
| agent_dev | `...help me with that?\n\n` | `\nASSISTANT: Sure, I can` | `\n\n\n` |

Po poprawie metryki (podzial po koncu maksymalnego ciagu bialych znakow z nowa linia, po jego ostatniej nowej linii; `artifacts/e006/boundary.py`) rozjazd dla def64 i nosuper64 wynosi **0,0% we wszystkich 8 zestawach** (przed poprawka def64 do 41%). Raport tylko informacyjny.

## 3. Osie na zbiorze rozwojowym (64k, 1 GB, baza `data1g64`: (b) = 4,3476 B/tok)

Wszystkie warianty przechodza bramki a, b (po nowej definicji: 0), c i NFD <= 1,10 (`artifacts/e006/gates_summary.md`). Determinizm: `ref64b` (druga budowa data1g64) = ten sam sha256 `7681a765...`; wybrany `sw12_64` zbudowany dwa razy i dwa razy zrecyklowany daje ten sam sha256 (`0e9aaf1a...` i `78d807d8...`).

| os / wariant | (b) B/tok | poprawa wazona [95%] | domeny z waga ponizej -2% | decyzja wg reguly | agent_dev / agent_dev_hermes | tokeny `<tool_call>...` |
|---|---:|---|---|---|---|---:|
| data1g64 (baza) | 4,3476 | - | - | - | 0 / 0 | 23 |
| Hermes 7% (`h7_64`) | 4,3470 | -0,01% [-0,02; -0,00] | brak | odrzucony | -3,33% / **+7,62%** | **13** |
| Hermes 15% (`h15_64`) | 4,3327 | -0,34% [-0,36; -0,33] | brak (kod -0,60%, EN -0,81%) | odrzucony, zachowany jako 64k-agent | -2,33% / **+9,24%** | **14** |
| superwordy 3/8 (`sw38_64`) | 4,3550 | +0,172% [+0,150; +0,204] | brak | przyjmowalny | +0,59% / +0,50% | 22 |
| superwordy 1/2 (`sw12_64`) | 4,3551 | +0,174% [+0,152; +0,205] | brak | **przyjety (najwiekszy punktowo)** | +0,64% / +0,52% | 23 |
| recykling na data1g64 (`rec_data1g64`) | 4,3481 | +0,012% [+0,011; +0,013] | brak | przyjmowalny | +0,05% / +0,05% | 23 |
| kombinacja: recykling na `sw12_64` (`rec_sw12_64`) | 4,3557 | +0,01% [+0,01; +0,01] wzgledem `sw12_64`; **+0,19% [+0,16; +0,22] wzgledem data1g64** | brak | **przyjety (krok 2)** | +0,05% / +0,05% (krok 2) | 23 |

Wnioski osi:
- **Hermes (7% i 15%):** na 7 zestawach bez agenta regula odrzuca (zysk 0, a przy 15% strata na EN i kodzie). To, co zmienia: znacznik `<tool_call>` i `</tool_call>` stają sie jednym tokenem (23 -> 13-14 tokenow na przykladowe wywolanie), a na agent_dev_hermes +7,6% (7%) i +9,2% (15%); na agent_dev w renderze natywnym -3,3% / -2,3% (tokenizer uczony na Hermes gorzej koduje natywny glaive). Przyjecie osi jest decyzja czlowieka (sekcja 9), zysk na agencie nie byl podstawa przyjecia.
- **Superwordy 3/8 i 1/2: zysk kompresji, ale OSTRZEZENIE modelowe.** Roznica sw12 vs sw38 to remis ([-0,01; +0,01]); regula po kolei od najwiekszego wybrala 1/2 o 0,002 pp przewagi punktowej. Koszt: PL traci (sw12: Wolne Lektury -0,34%, fineweb-2 -0,25%, finepdfs -0,18%; sw38 odpowiednio -0,18%, -0,17%, -0,10%), zyskuja kod, EN, matematyka. **Wynik E-005 (modele 30M, rowne bajty, 3 ziarna) przemawia przeciw wiekszemu udzialowi superwordow: nasz tokenizer bez superwordow ma BPB o 4,0% nizszy niz def64 z superwordami 1/4, a def128 jest gorszy od def64 o 3,5%.** Osie 3/8 i 1/2 mierzylismy tylko jako kompresje; ich przyjecie przez regule kompresji nie jest rekomendacja, a wybor 64k 1/2 trzeba czytac jako "najlepszy wg zamrozonej reguly kompresji", nie "najlepszy dla modelu".
- **Recykling:** usuwa tylko 125-153 martwych lisci z 65 280 (0,2%; osobny 128k: 912 z 130 816), zysk +0,01%, praktycznie nic; regula go przyjmuje, bo przedzial jest w calosci > 0.

## 4. Kandydaci koncowi (`artifacts/e006/kandydaci/`)

| kandydat | przepis | sha256 | bramki |
|---|---|---|---|
| 64k | domyslny + superwordy 1/2 + recykling (`rec_sw12_64`) | `78d807d8...` | a, b, c OK, NFD 1,0616 |
| 96k | `--nest-from` 64k (`rec_sw12_64_96`) | `1ce36c15...` | OK, NFD 1,0594 |
| 128k | `--nest-from` 96k (`rec_sw12_64_128`) | `2ba4e42c...` | OK, NFD 1,0570 |
| 128k bezposredni (informacyjnie) | `--nest-from` 64k | `8bad6144...` | OK, NFD 1,0568 |
| 128k osobny (informacyjnie) | `--base-vocab 65536 --total-vocab 131072`, superwordy 1/2, recykling (`rec_sep128`) | `205da0a1...` | OK, NFD 1,0577 |
| 64k-agent | domyslny na danych Hermes 15% (`h15_64`), odrzucony regula, zachowany | `14f3745a...` | OK, NFD 1,0643 |

Prefiks rodziny sprawdzony (`prefix_check.py`): kazdy z 65 536 tokenow 64k ma to samo ID w 96k i 128k (rowniez 256 specjalnych na 65280-65535), lista scalen 64k jest prefiksem 96k i 128k, 96k prefiksem 128k. Tokenizery 96k/128k maja 98 304 i 131 072 ID. Przykladowe wywolanie: 64k 23 tokeny, 96k 21, 128k 21, 64k-agent 14.

Regula 128k na zbiorze rozwojowym (PROGI.md, X = 3,9 / 4,7 / 6,2%): 64k -> 128k +8,85% [+8,78; +8,93], oplaca sie przy kazdym d_model; 64k -> 96k +5,24% (oplaca sie przy 2560 i 3072, nie przy 4096; bez osobnej reguly dla 96k); 96k -> 128k +3,43%. 128k lancuchowy = bezposredni (-0,0008%). **Koszt rodziny z jednego przepisu:** lancuchowy 128k jest o 0,09% [-0,10; -0,08] gorszy od `nested128_1g` z E-004 (przepis 1/4) i o 0,13% gorszy od osobnego 128k tego samego przepisu; zmiana przyjeta przy 64k (superwordy 1/2) nie przenosi sie wiec na korzysc przy 128k.

## 5. Zbior koncowy

Zrodla (rewizje przypiete, pliki `data/raw/final/*.jsonl`, manifest `data/final_manifest.json`; tabela sha256 w dzienniku, akapit "KOREKTA zamrozenia"): PL web `HuggingFaceFW/fineweb-2@af9c1333` plik `003_00000` (1804 dok.), PL PDF `HuggingFaceFW/finepdfs-edu@9cfabe21` plik `000_00012` (1423), PL naukowe `SlayerLab/polish-dynaword@cc80dd9a` podzbior `biblioteka_nauki` (999; licencje CC-BY / CC-BY-SA), EN `HuggingFaceFW/fineweb-edu@87f09149` `sample/100BT/012_00003` (1913), matematyka `HuggingFaceTB/finemath@e92b25a6` `finemath-4plus/train-00030` (1290), kod Python `common-pile/stackv2_edu_filtered@c354dbe8` `stack-edu-0080.json.gz`, licencje permisywne per dokument (MIT, Apache-2.0, BSD, ... ; 1837), agent `lambda/hermes-agent-reasoning-traces@b92885e4` config `kimi` (apache-2.0, natywny format Hermes, 1000 sesji). Nie znaleziono: Wikipedii PL z artykulow 2026 z weryfikowalna data utworzenia (zestaw pominiety), kodu z 2026 (zrodlo ma dane z 2023-2024; zbiory "GitHub 2025" nie podaja licencji per rekord, odrzucone).

Rozlacznosc: (1) nazwy plikow vs lista uzytych plikow wszystkich manifestow (nasze probki 0-2/testy/dev, tok64k, v8, v9, pOnczek; `artifacts/e006/used_sources.json`): brak uzycia; (2) identyfikatory dokumentow vs pliki konfiguracji siostrzanych (finepdfs, fineweb-edu 10BT): 0 wspolnych; (3) 13-gramy z naszymi danymi: po filtrze 0 dokumentow >= 20% (usunieto 196 + 77 + 1 + 87 + 210 + 163 dokumentow z kolejnych zestawow, w tym 16 po drugim skanie z danymi h15). Ostrzezenie: ponowne `final_set build` nadpisze pliki wersja bez filtra; stan zamrozony = `build` + `artifacts/e006/filter_final.py`.

## 6. Wynik koncowy (zbior koncowy, jeden pomiar, `artifacts/e006/final.md`, `final.json`)

Surowe B/tok (wazone (b)): data1g64 4,3267; nasz 64k 4,3338; 64k-agent 4,3142; 96k 4,5627; 128k 4,7206; 128k bezposredni 4,7205; 128k osobny 4,7268; nested128_1g (E-004) 4,7252.

| para (nasz vs odniesienie) | roznica wazonego (b) [95%] | werdykt | agent (agent_hermes_final) [95%] | werdykt agent |
|---|---|---|---|---|
| 64k vs data1g64 | +0,16% [+0,14; +0,19] | **wygrana** | -0,19% [-0,26; -0,13] | przegrana |
| 64k-agent vs data1g64 | -0,29% [-0,31; -0,27] | przegrana | +3,37% [+3,24; +3,50] | wygrana |
| 64k-agent vs wybrany 64k | -0,45% [-0,48; -0,42] | przegrana | +3,56% [+3,44; +3,70] | wygrana |
| 128k lancuchowy vs nested128_1g | -0,10% [-0,11; -0,08] | przegrana | -0,14% [-0,16; -0,13] | przegrana |
| 128k bezposredni vs nested128_1g | -0,10% [-0,11; -0,08] | przegrana | -0,14% [-0,16; -0,13] | przegrana |
| 128k osobny vs nested128_1g | +0,03% [+0,02; +0,05] | wygrana | +0,11% [+0,10; +0,13] | wygrana |
| 128k lancuchowy vs osobny | -0,13% [-0,15; -0,12] | przegrana | -0,25% [-0,28; -0,23] | przegrana |
| 128k lancuchowy vs bezposredni | +0,00% [-0,00; +0,00] | remis | -0,00% [-0,00; +0,00] | remis |

"Wygrana" = przedzial 95% w calosci > 0; zadna domena z waga nie ma przedzialu w calosci ponizej -2%. Regula 128k na zbiorze koncowym (informacyjnie; wiazaca jest ta z dev): 64k -> 128k +8,92% [+8,79; +9,06] (oplaca sie przy kazdym d_model), 64k -> osobny 128k +9,07% [+8,93; +9,20], 64k -> 96k +5,28% [+5,20; +5,36] (nie oplaca sie przy 4096; bez osobnej reguly), 96k -> 128k +3,46% [+3,40; +3,52]; odniesienie E-004 64k -> 128k +9,21%. Per domena: 64k wygrywa na kodzie (+0,26%), EN (+0,20%), matematyce (+0,33%), a traci na PL (-0,16 do -0,19%) i agencie (-0,19%); 64k-agent zyskuje +3,37% na agent_hermes_final kosztem kodu -0,38%, EN -0,82%, matematyki -0,13% wzgledem data1g64 (PL +0,10%).

## 7. Ograniczenia

- Jedna probka treningowa i jedno ziarno na wariant; przedzialy obejmuja tylko losowanie dokumentow testowych. Zyski osi to dziesiate i setne procenta, rzad wielkosci mniejszy niz przyrost 64k -> 128k.
- **Kompresja to nie jakosc modelu.** E-005 (modele 30M, rowne bajty, 3 ziarna): tokenizer bez superwordow ma BPB o 4,0% nizszy niz def64 z superwordami 1/4, def128 jest gorszy od def64 o 3,5%. Wybrany 64k ma wiecej superwordow (1/2) i regula kompresji go nie ostrzega: nalezy to czytac razem z E-005 i testem na modelu.
- Rozlacznosc z korpusami innych kandydatow sprawdzona tylko po nazwach plikow i identyfikatorach konfiguracji siostrzanych; tekstowo (13-gramy) tylko z naszymi danymi. Kod Stack v2 moze miec kopie plikow z korpusow opartych o GitHub/The Stack v1.
- Zbior koncowy: kod to tylko Python, agent to jedna rodzina (Kimi-K2.5, render natywny Hermes), PL ma 3 zestawy (inne niz rozwojowe), waga grup rowna po 25% (agent poza wagami). Dane z 2023-2024 (kod), brak "kodu z 2026" i Wikipedii 2026.
- Format Hermes dla glaive to propozycja renderu; nie sprawdzono, czy zespol przyjmie taki szablon. Tokenizer uczony na renderze Hermes gorzej koduje natywny glaive (agent_dev -2 do -3%).
- Determinizm sprawdzony dla 64k (data1g64 i wybrany `sw12_64` + recykling); 96k/128k budowane raz.
- Czasy treningu z obciazonej maszyny (do 5100 s dla 64k 1 GB przy 3-4 treningach naraz, RSS 14-30 GB); szybkosci tokenizacji nie mierzono.
- Zbior koncowy zostal zmierzony raz; po pomiarze niczego nie zmieniano.

## 8. Wniosek

Wg zamrozonej reguly kompresji 64k = domyslny przepis z superwordami 1/2 i recyklingiem (+0,16% wzgledem data1g64 na zbiorze koncowym, +0,19% na rozwojowym), czyli wygrana statystycznie, ale praktycznie remis (rzad 0,2%), a E-005 mowi, ze wiecej superwordow raczej szkodzi modelowi. Rodzina 96k/128k zagniezdzona lancuchowo kosztuje 0,10-0,13% wzgledem 128k z osobnego przepisu; 128k oplaca sie przy kazdym d_model z zakresu, 96k przy 2560 i 3072. Os agentowa Hermes zmniejsza przykladowe wywolanie z 23 do 14 tokenow i daje +3,4% na agencie zbioru koncowego kosztem okolo 0,3-0,9% na kodzie i EN: pozostaje wariantem 64k-agent do decyzji zespolu.

## 9. Pliki

`docs/DZIENNIK.md` (E-006), `docs/wyniki/e006-final.md`, `artifacts/e006/` (`final.md`, `final.json`, `final_pd.csv`, `final_candidates.json`, `step_*.md`, `pd_*.csv`, `gates/`, `gates_summary.md`, `boundary.*`, `disjoint*.json`, `used_sources.json`, skrypty `*.py`, `*.sh`), `artifacts/e006/kandydaci/{64k,96k,128k,128k-direct-informacyjnie,128k-osobny-informacyjnie,64k-agent}/` (`tokenizer.json`, `config.json`, `gates.json`), `configs/wagi/final-rowne.json`, `data/final_manifest.json`, `data/manifest.json`, kod `src/tokenizer_lab/{gates,fetch_data,evaluate,final_set}.py` i testy.
