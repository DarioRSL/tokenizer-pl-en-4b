# PROGI - szablon do zamrozenia PRZED pomiarem

**Status: SZKIC, NIE ZAMROZONE.** Wartosci ponizej sa puste (`...`) i wpisuje je autor badania.
Po wpisaniu: zmien status na "ZAMROZONE", dodaj date, zrob commit. Od tej chwili progow sie
nie zmienia po zobaczeniu wynikow. Jesli wynik jest "prawie", piszemy to wprost, nie
przesuwamy progu.

- Data zamrozenia: ...
- Commit z zamrozonymi progami: ...
- Zestawy testowe (nazwa, zrodlo, wersja, sha256): ...
- Probka do liczenia nieuzytych tokenow (opis, rozmiar): ...

## Metryki i progi

| Metryka | Co mierzy | Kierunek | Prog (do wpisania) |
|---|---|---|---|
| Bajty na token - PL | Ile bajtow UTF-8 polskiego tekstu przypada srednio na jeden token | wiecej = lepiej | >= ... |
| Bajty na token - EN | j.w. dla angielskiego | wiecej = lepiej | >= ... |
| Bajty na token - kod | j.w. dla kodu zrodlowego | wiecej = lepiej | >= ... |
| Bajty na token - agent | j.w. dla tekstow agentowych (wywolania narzedzi, JSON, logi) | wiecej = lepiej | >= ... |
| Kara NFD | O ile % wiecej tokenow daje ten sam tekst w NFD niz w NFC | mniej = lepiej | <= ... % |
| Nieuzyte tokeny | Jaki % tokenow slownika (bez specjalnych) nie pojawia sie w probce | mniej = lepiej | <= ... % |
| Tokeny-smieci | Ile tokenow to jeden znak powtorzony wiecej niz 8 razy | mniej = lepiej | <= ... |
| Odwracalnosc | Czy decode(encode(x)) == x dla wszystkich wierszy testowych | tylko 100% | = 100% |
| Wstrzykniecie | Czy "<|im_start|>" wpisane przez uzytkownika zamienia sie w token specjalny | tryb bezpieczny musi dzialac | tryb bezpieczny: tak |
| Koszt embeddingow | Parametry macierzy embeddingow jako % calego modelu | mniej = lepiej | <= ... % |

## Wyjasnienie metryk

**Bajty na token.** Tekst to bajty (litera "a" to 1 bajt, polskie "ą" to 2). Dzielimy liczbe
bajtow testu przez liczbe tokenow. Im wiecej bajtow miesci sie w jednym tokenie, tym krotsza
sekwencja i tanszy model. Mierzymy osobno na PL, EN, kodzie i tekstach agentowych, bo slownik
dobry dla jednego rodzaju tekstu moze byc slaby dla innego. Uwaga: bajty/token nie zalezy od
liczby znakow, wiec jest uczciwe miedzy jezykami o roznych alfabetach.

**Kara NFD.** To samo polskie "ą" mozna zapisac jako jeden znak (NFC) albo jako "a" plus
osobny ogonek (NFD). Tokenizer uczony na NFC czesto gorzej radzi sobie z NFD. Kara =
(tokeny w NFD / tokeny w NFC - 1) x 100%. Mala kara oznacza, ze tokenizer jest odporny na
rozne zapisy tego samego tekstu (np. teksty z roznych systemow).

**Nieuzyte tokeny.** Procent pozycji slownika, ktore w ogole nie pojawiaja sie na probce
tekstu. Takie tokeny prawie nie sa uczone w modelu (ich embeddingi to martwy ciezar, a czasem
zrodlo dziwnych zachowan). Wynik zalezy od wielkosci i rodzaju probki, wiec probke opisujemy
wyzej i nie porownujemy wynikow z roznych probek.

**Tokeny-smieci (ciag jednego znaku >8).** Liczba tokenow slownika, ktore sa jednym znakiem
powtorzonym wiecej niz 8 razy (np. "=========" albo "aaaaaaaaa"). Zwykle sa pozostaloscia
po nieoczyszczonych danych (ramki, separatory). Zajmuja miejsce w slowniku, a rzadko sie przydaja.

**Odwracalnosc.** Test, czy po zakodowaniu i odkodowaniu dostajemy dokladnie ten sam tekst.
Dla byte-level BPE bez normalizacji musi byc 100%; kazde odstepstwo to blad, nie "prawie dobrze".

**Test wstrzyknienia tokenow specjalnych.** Tokeny jak `<|im_start|>` oznaczaja np. poczatek
wiadomosci w rozmowie. Jesli uzytkownik wpisze taki tekst, a tokenizer zamieni go na prawdziwy
token specjalny, uzytkownik moze udawac role systemowa. Sprawdzamy dwa tryby: domyslny
(zwykle rozpoznaje tokeny, co jest informacja, nie bledem) i bezpieczny (tekst ma byc
potraktowany jak zwykly tekst). Wymagamy, zeby tryb bezpieczny dzialal.

**Koszt embeddingow.** Macierz embeddingow ma rozmiar slownik x d_model (d_model = wymiar
wektora jednego tokenu). Przy wspolnych wagach wejscia i wyjscia ("tied") liczy sie raz,
przy osobnych ("untied") dwa razy. Podajemy to jako % calego modelu (4,2 mld parametrow).
Przyklad rachunku (d_model = 3072, tied): 64 000 x 3072 = ok. 197 mln = ok. 4,7%.
To jest koszt, ktory wiekszy slownik musi "odrobic" krotszymi sekwencjami.

## Regula decyzji o rozmiarze slownika (zarejestrowana 2026-12-07, przed pomiarem krzywej)

**Status: ZAMROZONE 2026-12-07**, przed zobaczeniem wynikow pilota E-001 (krzywa B/tok od V).

Pytanie: czy slownik 128k (albo 100k) oplaca sie w modelu ~4.2B bardziej niz 64k.

Mechanizm: wiekszy slownik skraca tekst (mniej tokenow), ale kazdy token kosztuje wiecej,
bo warstwa wyjsciowa wybiera sposrod V tokenow (koszt 2 x d_model x V operacji na token).
Koszt na bajt tekstu = (operacje na token) / (bajty na token).

Regula: wiekszy slownik "splaca sie" kosztowo tylko wtedy, gdy **wazony wynik tokeny/bajt
(agregacja (b) z `docs/benchmark-wazony.md`) poprawia sie o wiecej niz X% na kazde
podwojenie slownika**, gdzie X to udzial warstwy wyjsciowej w operacjach na token przy 64k:

| d_model | X (prog na podwojenie, 64k -> 128k) |
|---|---|
| 2560 | ok. 3,9% |
| 3072 | ok. 4,7% |
| 4096 | ok. 6,2% |

(X = d_model x 64 000 / 4,2 mld; nie zalezy od tied/untied, bo odczyt embeddingu nie kosztuje
operacji. Tied/untied zmienia pamiec, nie ten rachunek.) Prawdziwe d_model modelu 4.2B
trzeba dostac od zespolu; do tego czasu podajemy zakres.

Wynik w przedziale X (przedzial ufnosci obejmuje prog) = "nie rozstrzygniete", nie "tak".
Uwagi z gory: to argument kosztowy, nie jakosciowy (o jakosci rozstrzyga A/B na malych
modelach); krzywa z pilota to zwykly BPE, a kandydaci zespolu uzywaja superwordow, wiec
nachylenie moze sie nie przenosic. Dla malych modeli rodziny (draft) prog jest duzo wyzszy
(patrz `docs/rodzina-modeli.md`).

## Czego te progi NIE rozstrzygaja

Progi sa bramka techniczna dla tokenizera. O tym, czy model wytrenowany na danym slowniku
jest lepszy, rozstrzygnie dopiero osobny eksperyment A/B (zapisany z gory w `docs/DZIENNIK.md`).
