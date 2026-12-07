# Projekt naszego tokenizera 64k i 128k (E-004) - prerejestracja

**Status: ZAMROZONE 2026-12-07, przed treningiem jakiegokolwiek wariantu E-004.**
Od commita z tym plikiem nie zmieniamy reguly wyboru po zobaczeniu wynikow. Jesli wynik jest
"prawie", piszemy to wprost.

## 1. Wymagania wziete z planow projektu

| Wymaganie | Skad | Co z tego wynika dla tokenizera |
|---|---|---|
| Model ok. 4,2B, PL/EN/kod/agenci | zadanie zespolu | wazony benchmark po tych domenach, nie sama polszczyzna |
| Rodzina modeli: draft, destylacja, przeszczep tokenizera | dyskusja zespolu (Remek) | wariant zagniezdzony: 64k jest prefiksem 128k (te same ID) |
| Inferencja w llama.cpp | kandydaci v8 i tok64k pilnuja zgodnosci | pre-tokenizer jako jeden regex; bez normalizera w pliku |
| Bezpieczenstwo agentow | kontrakt `encode_special_tokens=True` | bramka: zero wstrzykniec tokenow specjalnych |
| Tekst z roznych systemow (NFD) | kara NFD z E-001 (+30 do +43% na PL) | NFD w danych treningowych, bramka na mnozniku NFD |
| Otwarty, odtwarzalny proces | zasady Fabryki | manifest danych, ten sam sha256 przy dwoch budowach |

## 2. Domyslny przepis (punkt startowy) i ablacje

Kazda ablacja zmienia jeden czynnik wzgledem przepisu domyslnego, przy 64k i przy 128k.

| Czynnik | Domyslnie | Warianty do porownania | Dlaczego |
|---|---|---|---|
| Etap 1 (baza) | BPE, regex o200k z tiktoken (dzieli wielkie i male litery), cyfry pojedynczo | - | CamelCase w kodzie pęka; regex o200k jest w llama.cpp |
| Superwordy (etap 2) | zakres `line` (w obrebie linii, bez \n, wciec, cyfr, 2+ spacji) | brak superwordow; zakres `words4` | SuperBPE (arXiv 2503.13423); w publicznych wynikach Ani przepis z superwordami daje wiekszy zysk z podwojenia |
| Liczba superwordow | 1/4 slownika (16k przy 64k, 32k przy 128k) | 1/8 | ile miejsca oddac frazom kosztem slow |
| Nowa linia i wciecie | osobno | `\n` sklejone z wcieciem w jeden kawalek | w publicznej tabeli Ani to najwiekszy widoczny efekt na kodzie (4,58 vs 4,05 B/tok) |
| Cyfry | pojedynczo | grupy po 3 od prawej | arytmetyka modelu (Singh i Strouse, arXiv 2402.14903) kontra kompresja liczb |
| Dane | 300 MB, PL 35 / EN 28 / kod 25 / agent 7 / math 5 | 1 GB | nasycenie danych sprawdzono dotad tylko dla zwyklego BPE |
| NFD | 20% dokumentow PL dopisanych drugi raz w NFD | 0% | kara NFD |
| 128k | trenowane osobno | zagniezdzone na 64k | koszt kompresji wspolnych ID dla rodziny |
| Tokeny specjalne | 256 ID na koncu slownika, zgodne z kandydatami v8/tok64k, jesli nazwy sie pokrywaja | - | zgodnosc szablonu czatu w zespole |

## 3. Bramki twarde (przed jakimkolwiek wynikiem kompresji)

Wariant, ktory nie przejdzie bramek, odpada bez wzgledu na kompresje (`tokenizer-gates`):

1. odwracalnosc 100% (fuzz 20 000 napisow i wszystkie zestawy testowe),
2. 0 tokenow nieosiagalnych,
3. 0 trafien we wstrzyknieciu tokenow specjalnych w trybie bezpiecznym,
4. mnoznik NFD na PL nie gorszy niz 1,10 (v8 deklaruje +8,7%),
5. ten sam sha256 `tokenizer.json` przy dwoch budowach z tego samego wejscia,
6. pre-tokenizer jako pojedynczy regex (raport; brak = uwaga, nie odpada).

## 4. Regula wyboru

- **Zbior rozwojowy** (do wyboru wariantow): nasze 7 zestawow z `data/manifest.json`. Sa juz ogladane
  (E-001, E-002, E-003), dlatego sluza tylko do wyboru.
- **Metryka glowna**: wazony wynik tokeny/bajt (agregacja (b)), profil `publiczne-rowne`, bootstrap
  sparowany po dokumentach (2000 losowan, 95%). Odpornosc: Dirichlet jak w E-002.
- **Zmiana wzgledem domyslnego jest przyjmowana tylko wtedy**, gdy przedzial 95% poprawy jest w calosci
  powyzej zera i zadna domena z wagą nie traci wiecej niz 2% (przedzial calkowicie ponizej -2%).
  W pozostalych przypadkach zostaje wariant domyslny (prostszy). Zmiany z sumarycznym zyskiem
  przyjmowane sa po kolei, od najwiekszego.
- **Wyjatki z powodow projektowych** (np. cyfry pojedynczo dla arytmetyki, zagniezdzenie dla rodziny)
  sa dozwolone, ale musza byc zapisane z kosztem zmierzonym ta sama metoda.
- **Rozmiar 64k vs 128k**: rozstrzyga zamrozona regula z `PROGI.md`, bez zmian.
- **Zbior koncowy**: nowy, nieogladany, zbudowany z plikow, ktorych nie ma w danych treningowych ani w
  zbiorze rozwojowym (pozniejsze shardy FineWeb-2/FineWeb-Edu, kod z 2026, teksty agentowe spoza danych).
  Jego sha256 zapisujemy w dzienniku **przed** pierwszym pomiarem. Mierzymy go raz, po ustaleniu obu
  kandydatow (64k i 128k), i publikujemy wynik niezaleznie od tego, jaki wyjdzie.

## 5. Czego ten eksperyment nie rozstrzyga

Kompresja to koszt, nie jakosc modelu (korelacja kompresji z wynikiem modelu w pomiarze Kacpra:
rho = 0,16). Jedynym testem jakosci jest trening malych modeli i porownanie bitow na bajt (BPB)
na tych samych danych. To wymaga GPU i jest osobna decyzja.

## 6. Otwarte dane od zespolu (zmieniaja wynik, nie metode)

d_model i tied/untied embeddingi, wagi domen w mieszance pretreningu, szablon czatu i format
wywolan narzedzi, czy llama.cpp jest twardym wymaganiem.

## 7. Poprawka przed treningiem (2026-12-07, przed pierwszym wariantem E-004)

Zapisana po zbudowaniu narzedzi, przed treningiem jakiegokolwiek kandydata na 300 MB.
Nie zmienia reguly wyboru z sekcji 4.

1. **Regex bazy: `o200k-nl` zamiast golego o200k.** W o200k galaz interpunkcji dokleja `\r\n`,
   wiec granica przed nowa linia nie bylaby granica bazy i czesc tokenow (np. `".\n"`) bylaby
   nieosiagalna w tokenizerze dwuetapowym. Koszt tej zmiany zmierzymy jako ablacje: zwykle BPE na
   o200k (E-001) kontra zwykle BPE na `o200k-nl`, ta sama probka.
2. **Siatka ablacji przy 64k (pelna):** domyslny; bez superwordow; zakres `words4`; superwordy 1/8;
   `\n` sklejone z wcieciem; cyfry 3 od prawej; NFD 0%; dane 1 GB.
   **Przy 128k (ograniczona, z powodu czasu):** domyslny trenowany osobno; domyslny zagniezdzony na 64k;
   bez superwordow. Zmiany przyjete przy 64k przenosimy na 128k i potwierdzamy jednym pomiarem.
3. **Zbior rozwojowy dla agenta:** wiersze z tych samych zrodel co dane agentowe (glaive, SWE-agent),
   rozlaczne z probka treningowa. Oznaczone jako "te same zrodla co trening", wiec zawyzaja wynik
   agenta wszystkich naszych wariantow jednakowo; do porownan miedzy naszymi wariantami, nie z obcymi.

## 8. Poprawka w trakcie treningu (2026-12-07, przed odczytem jakiegokolwiek wyniku E-004)

Zapisana, gdy E-004 juz trenowal, ale zanim zobaczylismy jakikolwiek wynik.

1. **Dwie osie tylko do raportu kosztu, nie do przyjecia regula kompresji:** `\n` sklejone z wcieciem
   oraz cyfry w grupach po 3 od prawej. Powod: kandydatka tok64k odrzucila je z powodu szkod zmierzonych
   na modelach, nie na kompresji (bledy wciec w generowanym kodzie i gorsza arytmetyka; zrodla w jej
   README: https://github.com/slayerlabs/tokenizer/tree/main/Ania/tok64k). Tamte pomiary dotycza modeli
   ok. 1B-1,45B, wiec przeniesienie na 4,2B to zalozenie. Te osie mozna przyjac tylko po tescie na modelu.
   Kombinacji z nimi nie trenujemy.
2. **Nowa os do zarejestrowania przed treningiem: recykling martwych tokenow.** Po zbudowaniu tokenizera
   usuwamy tokeny nieuzywane na probce wzietej z DANYCH TRENINGOWYCH (nigdy z testow) i uzupelniamy
   zwolnione miejsca dalszymi scaleniami etapu 2, do tego samego rozmiaru. Regula wyboru jak w sekcji 4.
   Po recyklingu ponownie bramki i, dla 128k, sprawdzenie prefiksu rodziny zagniezdzonej.
3. **Definicja "wygranej" z kandydatami spoza naszego repo**, ustalona przed wynikami: ten sam rozmiar
   slownika, zbior koncowy rozlaczny z manifestami danych wszystkich porownywanych kandydatow, profil
   `publiczne-rowne`, przedzial 95% roznicy w calosci powyzej zera, wszystkie bramki zaliczone.
   Remis statystyczny nazywamy remisem.

## 9. Poprawka (2026-12-07 wieczorem, przed treningiem tej osi)

**Nowa os: udzial danych agentowych 15% zamiast 7%** (kosztem EN i kodu proporcjonalnie), przy 64k i
128k, na przepisie wybranym w E-004. Powod: w tekscie, ktory czyta agent, definicje narzedzi i wyniki
narzedzi to wieksza czesc niz zwykly tekst, a w naszym tescie dymnym (2,9% agenta) znacznik `<tool_call>`
zostaje rozbity na 4 tokeny, podczas gdy tokenizer z 11% agenta ma go jako jeden zwykly token (nie
specjalny, wiec bez ryzyka wstrzykniecia). Ocena: regula z sekcji 4 na zbiorze rozwojowym, a domena agent
raportowana osobno; przy tej osi strata na PL lub kodzie jest kosztem do decyzji czlowieka, nie bramka.

## 10. Poprawka po E-004 (2026-12-07 wieczorem, przed treningiem tych osi)

1. **Os z sekcji 9 zmieniona przed treningiem.** W naszych danych agentowych (glaive, SWE-agent) napis
   `<tool_call>` wystepuje 0 razy, wiec samo zwiekszenie udzialu do 15% nie nauczy tego znacznika. Os
   brzmi teraz: dane agentowe renderowane w formacie Hermes/Qwen (`<tools>`, `<tool_call>`,
   `<tool_response>` jako zwykly tekst) przy 7% oraz przy 15%. Format to propozycja, decyzja o szablonie
   czatu nalezy do zespolu.
2. **Nowa os: udzial superwordow 3/8 i 1/2 przy 64k** (1/8 przegralo z 1/4, a zagniezdzone 128k z 63%
   superwordow wygralo z osobnym z 25%; wiekszych udzialow przy 64k nie testowano).
3. **Recykling martwych tokenow** (sekcja 8 pkt 2) na przepisie wybranym w E-004.
4. **Zbior koncowy** budujemy teraz: zrodla rozlaczne z manifestami danych naszych, tok64k
   (corpus, bench, bench2) i v8 (v9base56c, v9d, v8). Sha256 trafia do dziennika przed pierwszym
   pomiarem; mierzymy raz, po ustaleniu kandydatow, i publikujemy wynik niezaleznie od wyniku.
   Wynik E-004 wzgledem v8 i tok64k na zbiorze rozwojowym traktujemy jako nierozstrzygniety, bo nasze
   dane treningowe pochodza z tych samych rodzin zrodel co zbior rozwojowy (np. kod:
   codeparrot-clean-train vs codeparrot-clean-valid).

## 11. Poprawka (2026-12-07 wieczorem): rodzina 64k / 96k / 128k, przed treningiem 96k

Kandydaci do prezentacji to rodzina z jednego przepisu, zagniezdzona lancuchowo: 64k jest prefiksem
96k, a 96k prefiksem 128k (te same ID i te same ID tokenow specjalnych w calej rodzinie). 96k budujemy
`--nest-from` wybranego 64k, a 128k `--nest-from` 96k. Do porownania informacyjnie: 128k zagniezdzony
bezposrednio na 64k (E-004). Regula 128k z PROGI.md bez zmian; 96k raportujemy jako punkt posredni
krzywej, bez osobnej reguly. Czwarty wariant: 64k z osia agentowa (Hermes, 15%), jesli regula jej nie
przyjmie, pokazany jako wariant pod agentow z kosztem na PL/EN/kodzie.
