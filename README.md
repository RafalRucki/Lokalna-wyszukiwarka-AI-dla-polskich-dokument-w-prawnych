# AI Document Assistant (RPMS · Local AI)

Lokalna wyszukiwarka fragmentów w polskich dokumentach prawnych. Użytkownik zadaje pytanie po polsku i dostaje
5 **oryginalnych fragmentów** z nazwą pliku, stroną i paragrafem. Program niczego nie streszcza, nie generuje
odpowiedzi i nie udziela porad prawnych: pokazuje źródło, a ocenę zostawia prawnikowi. Wszystko działa na jednym
komputerze, bez wysyłania dokumentów do internetu.

**Status:** projekt własny, prototyp (jeden użytkownik, bez logowania, dostęp tylko z tego samego komputera).
Od grudnia 2026 r. prace są wstrzymane: technologia działa lokalnie, ale wersja komercyjna wymaga wsparcia prawnego
(licencje modeli, RODO, tajemnica zawodowa, AI Act; szczegóły w [DECYZJE.md](DECYZJE.md), sekcja 14).
To nie jest produkt gotowy do sprzedaży.

Uzasadnienie każdej decyzji technicznej i pomiary, na których się opiera: **[DECYZJE.md](DECYZJE.md)**.

## Co robi

- Biblioteka dokumentów: PDF z warstwą tekstową albo TXT, do 10 MB i 500 stron, dodawane przeciągnięciem.
- Indeksowanie w tle: plik jest od razu przyjęty, a podział na fragmenty i obliczenia trwają w osobnym wątku.
  Przerwana praca wznawia się po ponownym uruchomieniu.
- Wyszukiwanie hybrydowe: po słowach (BM25) i po znaczeniu (model E5-small), połączone metodą RRF i ocenione
  jeszcze raz przez reranker.
- Wynik: 5 fragmentów z dosłownym tekstem, nazwą pliku, stronami i numerem paragrafu, z podświetleniem słów
  z pytania. Wyszukiwanie można zawęzić do wybranych dokumentów.
- Ustawy podzielone na przepisy: aplikacja potrafi wczytać ustawy przygotowane tak, że jeden fragment to jeden
  przepis z numerem (format opisany w `app/law_text.py`). Narzędzie, które buduje takie pliki z oficjalnych źródeł,
  nie jest częścią tego repozytorium.

## Jak działa wyszukiwanie

```
pytanie
  ├─ BM25 (słowa)           → 200 najlepszych fragmentów
  └─ E5-small (znaczenie)   → 200 najlepszych fragmentów (dokładne porównanie ze wszystkimi wektorami)
        ↓
  RRF: jedna lista według miejsc na obu listach
        ↓
  20 kandydatów (2 miejsca zarezerwowane dla samego BM25 i 2 dla samego E5)
        ↓
  reranker (cross-encoder MMARCO): dokładna ocena każdej pary pytanie–fragment
        ↓
  5 fragmentów z oryginalnym tekstem i lokalizacją
```

Dokumenty i ich tekst przechowuje SQLite (źródło prawdy). Wektory leżą w ChromaDB jako dane pochodne, które zawsze
można odtworzyć z bazy SQLite.

## Wyniki pomiarów

Pomiar z 2026-12-09: prawdziwa aplikacja, 64 akty prawne (53 polskie i 11 unijnych) z oficjalnych źródeł,
41 049 przepisów, MacBook Air M1 z 8 GB RAM. W nawiasach 95% przedział ufności (Wilsona).

| | Wynik |
|---|---|
| Pytania egzaminacyjne (106): właściwy przepis na 1. miejscu | 85 (80,2%; 71,6–86,7%) |
| Pytania egzaminacyjne: właściwy przepis w pierwszej piątce | 99 (93,4%)\* |
| Pytania językiem klienta (60): właściwy przepis w pierwszej piątce | 31 (51,7%)\* |
| Czas wyszukiwania: mediana / 95% pytań | 0,54 s / 1,05 s |
| Dla porównania: tekst cięty co 1000 znaków, 1. miejsce (pomiar z 2026-12-07, 20 aktów) | 53 z 106 (50,0%) |

\* Pomiar przypisywał każdej części długiego przepisu („część n z m”) zakres całego przepisu, co mogło zawyżyć
trafienia. Kontrola z 2026-12-14: wynik na 1. miejscu na egzaminie bez zmian (85), pierwsza piątka na egzaminie
co najmniej 98 ze 106, a w pytaniach klienta co najmniej 27 z 60.

Zastrzeżenia:
- To wyniki na zbiorze **rozwojowym**, na którym system był strojony, a nie gwarantowana skuteczność. Niezależnego
  zbioru testowego jeszcze nie uruchomiono.
- Trafienie: fragment obejmuje co najmniej połowę wskazanego przepisu albo 400 jego znaków.
- Właściwe przepisy dla 60 pytań klienta wskazał model językowy; prawnik ich nie sprawdził.
- Teksty ustaw to wersje informacyjne (tekst ujednolicony Kancelarii Sejmu, wersje skonsolidowane UE) według stanu
  z 2026-12-07, a nie teksty urzędowe.

## Uruchomienie

Sprawdzone tylko na macOS z procesorem Apple Silicon (M1) i Pythonem 3.11. Reranker używa wersji modelu
przygotowanej dla ARM64. Instalacji od zera na czystym komputerze nie sprawdzano.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock-macos-arm64.txt   # dokładne wersje (macOS ARM64)
```

Modele nie są częścią repozytorium (licencje: sekcja niżej). Pobiera się je raz, z przypiętej wersji, do
`data/models/`. Aplikacja sprawdza sumy SHA-256 plików i potem nie łączy się z siecią.

```bash
# E5-small (wektory znaczenia)
.venv/bin/python -c "from app.embeddings import download_model; download_model()"

# Reranker MMARCO (dwa pliki)
.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
from app.retrieval.reranker import FILES, REPO, REVISION, RerankerConfig, verify_reranker_files
for name in FILES:
    hf_hub_download(REPO, name, revision=REVISION, cache_dir="data/models")
verify_reranker_files(RerankerConfig())
PY
```

Start:

```bash
./start_demo.sh                    # http://127.0.0.1:8100/
PORT=8110 ./start_demo.sh          # inny port
DATA_DIR=data/demo ./start_demo.sh # osobny katalog danych
```

Ustawienia przez zmienne środowiskowe (lista w `.env.example`; aplikacja nie wczytuje pliku `.env`). Najważniejsze:
`DATA_DIR`, `EMBEDDING_CACHE_DIR`, `RETRIEVAL_PROFILE` (`k2` domyślnie, `c3` wycofanie), `LAW_LIBRARY_DIR`
(katalog ustaw podzielonych na przepisy; domyślnie nieustawiony).

## Bezpieczeństwo

- Serwer nasłuchuje tylko na `127.0.0.1` i **nie ma logowania**. Nie uruchamiać go z `--host 0.0.0.0` ani z kilkoma
  procesami (`--workers`); jeden katalog danych może mieć tylko jeden proces.
- Ochrona interfejsu: lista dozwolonych hostów (przeciw DNS rebinding), sprawdzanie `Origin` i `Sec-Fetch-Site`
  (przeciw CSRF), restrykcyjne nagłówki CSP, limity rozmiaru i liczby równoległych żądań.
- Treść dokumentów jest traktowana jako niezaufane dane i wyświetlana wyłącznie jako tekst (ochrona przed XSS).
- Logi nie zawierają treści dokumentów; brak telemetrii.

## Licencje modeli

Modele pobiera użytkownik; repozytorium ich nie zawiera i nie rozpowszechnia. Ocena poniżej jest własna, to nie jest
opinia prawna.

| Model | Rola | Licencja wag | Dane treningowe | Ocena do użytku komercyjnego |
|---|---|---|---|---|
| `intfloat/multilingual-e5-small` | wektory znaczenia | MIT | m.in. MS MARCO („non-commercial research purposes only”) | warunkowo dopuszczalny, do potwierdzenia |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | reranker | Apache-2.0 | wyłącznie mMARCO (tłumaczenie MS MARCO) | istotne ograniczenie: wymaga opinii prawnej albo zamiany |

## Zawartość repozytorium

| Ścieżka | Zawartość |
|---|---|
| `app/main.py` | aplikacja FastAPI, uruchamianie usług, middleware |
| `app/documents.py`, `document_validation.py`, `text_extraction.py` | przyjmowanie plików, walidacja, odczyt tekstu (pypdf) |
| `app/chunking.py`, `app/law_text.py` | podział tekstu na fragmenty; ustawy podzielone na przepisy |
| `app/embeddings.py`, `app/index_spec.py` | model E5-small (ONNX Runtime) i specyfikacja zgodności indeksu |
| `app/retrieval/` | BM25, wyszukiwanie wektorowe, RRF, reranker, cały pipeline (`search.py`) |
| `app/storage/` | katalog SQLite, magazyn wektorów, rekoncyliacja i przebudowa, blokada katalogu danych |
| `app/indexing/` | kolejka zadań i wątek indeksowania w tle, sprzątanie po usunięciu |
| `app/security.py`, `request_limits.py`, `concurrency_limits.py` | ochrona lokalnego interfejsu i limity |
| `app/static/` | interfejs: HTML, CSS i JavaScript (ES modules) bez bibliotek i bez kroku budowania |
| `start_demo.sh` | uruchomienie z kontrolą środowiska, modeli i wolnego portu |

Poza repozytorium zostały: modele, dane (teksty ustaw, pytania egzaminacyjne i ich klucze), testy automatyczne
i skrypty pomiarowe, kod badawczy generowania odpowiedzi (wynik negatywny, DECYZJE.md, sekcja 1) oraz dokumentacja
wewnętrzna. Komentarze w kodzie odwołują się czasem do tej dokumentacji (np. `RAPORT_POSTEPU.md`, `docs/...`);
tych plików tu nie ma.

## Autorstwo i prawa

**Autor** odpowiadał za cel i zakres projektu, wymagania, wybór źródeł danych i metody pomiaru, zatwierdzanie
architektury, progów jakości i kolejnych etapów oraz za decyzje o przyjęciu albo odrzuceniu zmian na podstawie
pomiarów.

**Kod, testy i dokumentację techniczną** pisał według tych decyzji asystent AI Claude Code (Anthropic). Zmiany
sprawdzały testy automatyczne i pomiary.

Repozytorium nie ma licencji open source. Kod jest udostępniony do wglądu; regulamin GitHuba pozwala też innym
użytkownikom przeglądać go i tworzyć kopie (fork) w serwisie. Poza tym używanie, modyfikowanie i rozpowszechnianie
kodu wymagają zgody autora.

Copyright © 2026 Rafał Rucki. All rights reserved.
