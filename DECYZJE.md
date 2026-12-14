# Dlaczego tak, a nie inaczej

Każda sekcja opisuje jedną decyzję: co wybrano, dlaczego, co odrzucono i na podstawie jakiego pomiaru. Pliki wyników
pomiarów są w repozytorium prywatnym; przy liczbach podane są daty pomiarów. Zasada projektu: ranking nie zmienia się
bez pomiaru, a wynik ujemny też się zapisuje.

## 0. Jak mierzyliśmy

- **Prawdziwe prawo zamiast danych syntetycznych.** Pierwsze etapy mierzono na fikcyjnych dokumentach i to zawyżało
  ocenę. Na prawdziwych ustawach ta sama wersja programu dawała właściwy przepis na 1. miejscu tylko w połowie pytań
  (sekcja 8). Od tej pory jakość oceniamy wyłącznie na prawie z oficjalnych źródeł.
- **Korpus:** 64 akty (53 polskie, 11 unijnych) pobrane 2026-12-07 przez oficjalne interfejsy: API ELI Kancelarii
  Sejmu i Cellar Urzędu Publikacji UE, bez kopiowania ze stron. Użyte wersje (tekst ujednolicony Kancelarii Sejmu,
  wersje skonsolidowane UE) mają moc informacyjną, nie urzędową.
- **Pytania:** 106 pytań z egzaminów wstępnych na aplikacje prawnicze, z urzędowym kluczem odpowiedzi, oraz 60 pytań
  zadanych językiem klienta. Właściwe przepisy do pytań klienta wskazał model językowy; prawnik ich nie sprawdził.
- **Trafienie:** zwrócony fragment obejmuje co najmniej połowę wskazanego przepisu albo 400 jego znaków.
  „Top-1” oznacza właściwy przepis na 1. miejscu, „top-5” w pierwszej piątce. Przedziały ufności 95% liczone metodą
  Wilsona.
- **Podział zbiorów:** wszystkie liczby poniżej pochodzą ze zbioru rozwojowego, na którym program był strojony.
  Osobny zbiór kontrolny i przyszły zbiór testowy są odłożone i nie służą do strojenia.

## 1. Wyszukiwarka źródeł zamiast odpowiedzi generowanej przez AI

**Decyzja:** program zwraca dosłowne fragmenty z nazwą pliku, stroną i paragrafem. Nie pisze odpowiedzi.

**Dlaczego:** sprawdziliśmy generowanie odpowiedzi lokalnym modelem językowym (Qwen3-4B, llama.cpp) i automatyczną
weryfikację tych odpowiedzi modelem NLI. Na laptopie z 8 GB RAM odpowiedzi myliły strony umowy i kwoty, a weryfikacja
odrzucała większość poprawnych odpowiedzi. Wynik: NO-GO. W pracy prawnika błędna odpowiedź podana pewnym tonem jest
gorsza niż jej brak, a dosłowny fragment ze źródłem można sprawdzić w kilka sekund.

**Odrzucone:** odpowiedź generowana przez model (lokalnie albo w chmurze), automatyczna weryfikacja NLI.

## 2. Wszystko na jednym komputerze

**Decyzja:** modele, baza i wyszukiwanie działają lokalnie, bez sieci. Serwer jest dostępny tylko z tego samego
komputera.

**Dlaczego:** dokumenty kancelarii są objęte tajemnicą zawodową i RODO. Brak wysyłki do zewnętrznych usług usuwa
całą klasę ryzyk: wyciek u dostawcy, umowy powierzenia danych, transfer poza UE. Koszt: ograniczenie do małych modeli,
które mieszczą się w 8 GB RAM.

## 3. Dwie metody wyszukiwania naraz: słowa i znaczenie

**Decyzja:** każde pytanie przechodzi przez BM25 (wyszukiwanie po słowach) i przez model E5-small (wyszukiwanie po
znaczeniu). Każda metoda wybiera 200 fragmentów.

**Dlaczego:**
- BM25 działa jak indeks na końcu książki: znajduje dokładne terminy prawnicze, numery i nazwy („zachowek”,
  „art. 415”), a rzadkie słowa liczą się bardziej niż częste. Nie rozumie jednak synonimów.
- E5-small zamienia pytanie i każdy fragment na 384 liczby opisujące znaczenie. Dzięki temu pytanie o „szefa” może
  znaleźć przepis o „pracodawcy”, choć oba teksty nie mają wspólnych słów.
- Metody uzupełniają się nawzajem. Pomiar z 2026-12-08 (ustawy podzielone na przepisy): cały system 80,2% trafień
  na 1. miejscu, samo BM25 75,5%.

**Odrzucone:** tylko jedna z metod.

## 4. Łączenie list metodą RRF

**Decyzja:** dwie listy łączy RRF (Reciprocal Rank Fusion) ze stałą k = 60. Fragment dostaje
1 / (60 + miejsce) punktów z każdej listy, na której się znalazł.

**Dlaczego:** wyniki BM25 i E5 mają zupełnie inne skale, więc nie da się ich po prostu dodać. RRF patrzy tylko na
miejsca na listach. Wygrywa fragment, który obie metody uznały za dobry, nawet jeśli żadna nie dała go na 1. miejsce.
Stała 60 to wartość standardowa z literatury; zmniejsza przewagę 1. miejsca, żeby jedna metoda nie dominowała.

**Zabezpieczenie (profil K2):** z 20 miejsc dla kandydatów 2 są zarezerwowane dla najlepszych wyników samego BM25
i 2 dla samego E5. Fragment, którego jedna metoda była bardzo pewna, a druga go nie znalazła, nadal trafia do
rerankera.

## 5. Reranker tylko dla 20 kandydatów

**Decyzja:** 20 najlepszych kandydatów po RRF ocenia jeszcze raz cross-encoder (MMARCO). Czyta on pytanie
i fragment razem, więc ocenia dokładniej niż BM25 i E5, które porównują je osobno.

**Dlaczego 20:** reranker jest dokładny, ale wolny: ok. 30–35 ms na jedną parę pytanie–fragment. W pomiarze na małej
bibliotece zajmował ok. 700 z ok. 710 ms całego wyszukiwania (wektory 0,8 ms, BM25 1,9 ms, RRF 0,1 ms). Ocena
wszystkich 41 tys. przepisów trwałaby ok. 20 minut na jedno pytanie.

**Konsekwencja:** reranker nie naprawi błędu, którego nie widzi. W pomiarze na danych syntetycznych 14 z 18 błędów
wynikało z tego, że właściwego fragmentu nie było wśród 20 kandydatów. Większa pula to możliwy kierunek, ale każdy
dodatkowy kandydat kosztuje kolejne ok. 30 ms.

## 6. Dokładne porównanie wektorów zamiast HNSW

**Decyzja:** wektor pytania jest porównywany z wektorami **wszystkich** fragmentów (dokładny cosinus na macierzy
w pamięci RAM). Przybliżony indeks HNSW wbudowany w ChromaDB nie jest używany do zapytań.

**Dlaczego:** w diagnozie 160 budów indeksu HNSW:
- gubił 2,3–3,4% dobrych kandydatów (Recall@200 96,6–97,7% względem wyszukiwania dokładnego);
- dawał inne wyniki po ponownym otwarciu kolekcji;
- niektórych wektorów nie znajdował nigdy, nawet przy maksymalnych ustawieniach przeszukiwania.

Wyszukiwanie dokładne daje za każdym razem identyczny wynik, a przy tej skali jest szybkie: 2,2 ms przy 50 tys.
wektorów (mediana, M1). To mniej niż 1% czasu całego wyszukiwania. HNSW opłaca się dopiero przy milionach wektorów.
Aplikacja ostrzega, gdy liczba wektorów przekroczy 50 tys.

## 7. Mały model E5-small i bez modelu językowego w wyszukiwaniu

**Decyzja:** zostaje `multilingual-e5-small`. Pytanie nie jest przerabiane przez model językowy przed wyszukiwaniem.

**Dlaczego:** pomiar z 2026-12-08 (23 akty, ustawy podzielone na przepisy):

| Wariant | Egzamin top-1 | Egzamin top-5 | Klient top-5 | Koszt |
|---|---|---|---|---|
| **E5-small (wybrany)** | 85 / 106 | 99 / 106 | **32 / 60** | ok. 9 min na 16 tys. wektorów |
| E5-base (większy model) | 86 / 106 | 100 / 106 | 30 / 60 | ok. 4 razy wolniej |
| E5-small + tłumacz pytań Qwen3-4B | 59 / 106 | 85 / 106 | 26 / 60 | +4,3 s na pytanie |

- Większy model nie poprawia wyniku w granicach przypadku, a liczy wektory ok. 4 razy dłużej.
- Tłumacz miał zamieniać język potoczny na język ustawy. Zamiast tego powtarzał pytanie innymi słowami i wyraźnie
  szkodził: top-1 spadło z 85 do 59.

## 8. Ustawy dzielone na przepisy

**Decyzja:** ustawa jest dzielona według swojej struktury: jeden fragment to jeden paragraf, ustęp albo krótki
artykuł, zawsze z nazwą aktu i numerem (np. „Kodeks rodzinny i opiekuńczy, art. 1 § 1”). Przepis dłuższy niż ok.
1200 znaków jest dzielony na części „część n z m”.

**Dlaczego:** cięcie co 1000 znaków nie zna granic przepisów. Fragment mógł zaczynać się w połowie jednego artykułu
i kończyć w następnym; w Kodeksie pracy ok. 61% artykułów było rozciętych.

Pomiar z 2026-12-08 (22 akty, te same modele, zmieniony tylko podział tekstu):

| Cały system | Cięcie co 1000 znaków | Podział na przepisy |
|---|---|---|
| Egzamin, top-1 | 53 / 106 (50,0%) | **85 / 106 (80,2%)** |
| Egzamin, top-5 | 97 / 106 (91,5%) | 99 / 106 (93,4%) |
| Egzamin, cały przepis w top-5 | 86 / 106 (81,1%) | **99 / 106 (93,4%)** |
| Tekst do przeczytania w top-5 | ok. 4150 znaków | ok. 2110 znaków |
| Język klienta, top-5 (20 pytań) | 10 / 20 | 7 / 20 |

- Największą poprawę dało lepsze przygotowanie tekstu, a nie większy model (sekcja 7).
- Na pytaniach klienta wynik był gorszy, ale 20 pytań to za mało na wniosek. Język klienta pozostaje nierozwiązany:
  w późniejszym pomiarze na 60 pytaniach właściwy przepis był w pierwszej piątce mniej więcej w połowie przypadków.
- W aplikacji z 64 aktami (41 049 przepisów, pomiar z 2026-12-09) wynik egzaminu pozostał ten sam: 85 / 106 i 99 /
  106, choć aktów było prawie trzy razy więcej.
- **Znana usterka pomiaru:** 1136 przepisów jest podzielonych na części. Pomiar przypisywał każdej części zakres
  całego przepisu, co mogło zawyżyć trafienia. Kontrola z 2026-12-14: top-1 egzaminu bez zmian (85), top-5 egzaminu
  co najmniej 98 / 106, top-5 klienta co najmniej 27 / 60. Poprawa samego pomiaru jest zaplanowana osobno.

**Odrzucone (wynik ujemny, 2026-12-08):** dodanie nazwy rozdziału do fragmentu, szukanie w całym artykule
i zawężanie do kategorii prawa wybranej przez prawnika. Żadna z tych zmian nie poprawiła wyniku pytań klienta.

## 9. Dokumenty użytkownika: fragmenty po 1000 znaków w obrębie jednej strony

**Decyzja:** zwykłe dokumenty (umowy, pisma) są dzielone na fragmenty po 1000 znaków z zakładką 150 znaków.
Fragment nigdy nie przekracza granicy strony.

**Dlaczego:** dla dowolnego dokumentu nie znamy struktury, więc podział znakowy jest bezpiecznym domyślnym wyborem.
Granica strony gwarantuje, że podany numer strony jest zawsze prawdziwy. Podział na przepisy działa tylko dla plików
ustaw oznaczonych specjalnym znacznikiem, więc wcześniej policzone wektory dokumentów użytkownika pozostają ważne.

## 10. SQLite jako źródło prawdy, ChromaDB jako dane pochodne

**Decyzja:** wszystko, co ważne (tekst, fragmenty, lokalizacje, zadania), jest w SQLite. Wektory w ChromaDB zawsze da
się odtworzyć z SQLite.

**Dlaczego:**
- Awaria w połowie zapisu (np. wyłączony komputer) nie może zostawić rozjechanych danych. Każdy zapis do SQLite to
  jedna transakcja. Kolejność zapisów (katalog → wektory → wpisy indeksu, przy usuwaniu odwrotnie) jest dobrana tak,
  żeby każdą przerwaną operację naprawiła rekoncyliacja przy następnym starcie.
- Rekoncyliacja porównuje konkretne skróty SHA-256 fragmentów, a nie tylko ich liczbę, więc wykrywa rozbieżność także
  wtedy, gdy liczba wektorów się zgadza.
- Model adresowany treścią: identyczny plik albo identyczny fragment zapisuje się raz, a wektor jest liczony raz,
  nawet jeśli fragment występuje w wielu dokumentach.
- Przechowywany jest tylko wyodrębniony tekst, nie oryginalne pliki. Wektory nie zawierają danych dokumentu.

## 11. Specyfikacja indeksu pilnuje zgodności wektorów

**Decyzja:** model, jego wersja i sumy SHA-256 plików, sposób liczenia wektorów i parametry podziału tekstu są
zapisane w specyfikacji indeksu. Jej skrót wyznacza nazwę kolekcji wektorów.

**Dlaczego:** wektory z dwóch różnych modeli albo z różnego podziału tekstu nie są porównywalne, a ich pomieszanie
psuje wyniki po cichu. Przy niezgodnej specyfikacji aplikacja odmawia indeksowania i wymaga przebudowy. Ustawienia
samego wyszukiwania (profil `k2` albo `c3`) można zmieniać bez ponownego liczenia wektorów.

## 12. Indeksowanie w tle

**Decyzja:** po wgraniu pliku program od razu odpowiada „przyjęto”. Podział na fragmenty i liczenie wektorów robi
jeden wątek w tle z trwałą kolejką zadań w SQLite (dzierżawy zadań, ponowienia po błędzie).

**Dlaczego:**
- Liczenie wektorów dla dużego zbioru trwa długo: wczytanie 64 ustaw zajęło ok. 30 minut (1803 s), jednorazowo.
  W tym czasie można szukać w dokumentach zaindeksowanych wcześniej.
- Kolejka zapisana w bazie sprawia, że po wyłączeniu komputera praca wznawia się tam, gdzie stanęła.
- Jeden wątek i jedna współdzielona instancja modelu E5 mieszczą się w 8 GB RAM.
- Usuwanie dokumentu i zapis wektorów biorą tę samą blokadę, więc nie powstaje wektor dla właśnie usuniętego
  fragmentu.

## 13. Interfejs bez frameworków i lokalne zabezpieczenia

**Decyzja:** interfejs to zwykły HTML, CSS i moduły JavaScript, bez bibliotek, bez kroku budowania i bez zasobów
z internetu.

**Dlaczego:**
- Mniej zależności oznacza mniej kodu do sprawdzenia pod kątem bezpieczeństwa i licencji.
- Restrykcyjna polityka CSP blokuje skrypty i style osadzone w stronie oraz połączenia zewnętrzne.
- Treść dokumentów jest niezaufana (może zawierać np. kod HTML albo próbę wstrzyknięcia poleceń), dlatego jest
  wyświetlana wyłącznie jako tekst.
- Brak logowania jest świadomym ograniczeniem prototypu. Dlatego serwer przyjmuje połączenia tylko z tego samego
  komputera, sprawdza nagłówek `Host` (przeciw DNS rebinding) oraz `Origin` i `Sec-Fetch-Site` (przeciw CSRF).
  Wersja dla wielu użytkowników wymagałaby kont i izolacji danych.

## 14. Dlaczego projekt jest wstrzymany

Wersja lokalna działa i jest gotowa do pokazu. Wersja komercyjna jest zablokowana głównie przez sprawy prawne,
których nie da się rozwiązać bez prawnika:

| Sprawa | Stan |
|---|---|
| Licencje modeli: dane treningowe MS MARCO są przeznaczone wyłącznie do badań niekomercyjnych | potrzebna opinia prawna albo wymiana rerankera |
| Podstawa korzystania z tekstów ustaw i pytań egzaminacyjnych (art. 4 prawa autorskiego), warunki API Sejmu | ocena własna; warunków API nie opisano |
| Weryfikacja właściwych przepisów do pytań przez prawnika | dziś tylko etykiety modelowe |
| RODO: rola dostawcy, umowa powierzenia, ocena skutków (DPIA) | do przygotowania |
| Tajemnica zawodowa: stanowiska samorządów adwokackiego i radcowskiego wobec narzędzi AI | do sprawdzenia |
| AI Act: klasyfikacja systemu i obowiązki | ocena wstępna |
| Odpowiedzialność za wyniki i pierwszy użytkownik | decyzja otwarta |

Najważniejszy nierozwiązany problem techniczny to pytania zadane językiem klienta. Kolejny krok wymaga wiedzy
prawniczej, np. bazy typowych pytań z przepisami zatwierdzonymi przez prawnika, a nie większego modelu.
