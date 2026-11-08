# ZAB: projekt zaliczeniowy (Zadanie 1, wersja A)

Analiza braków danych i imputacja w modelu ANCOVA:
`chg = β0 + β1·TRT + β2·Y_T1 + ε`.
Zbiór: `data/raw/ka13.csv` (oryginalnie `ka13(in).csv`).

## Zespół
- ...

## Struktura
```
data/raw/     surowe dane (nie modyfikujemy)
notebooks/    analizy, jeden notebook na punkt zadania
src/          wspólne funkcje
output/       wykresy i tabele generowane z kodu (poza gitem)
report/       raport końcowy (Quarto → HTML)
docs/         treść zadania
```

## Uruchomienie (pierwszy raz)
1. Zainstaluj uv:
   `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Zainstaluj Quarto: `winget install --id Posit.Quarto`
3. Sklonuj repo i w jego katalogu wykonaj:
   ```
   uv sync
   uv run nbstripout --install --attributes .gitattributes
   ```
4. W VS Code wybierz kernel/interpreter `.venv`.

## Praca w zespole

- Nowa biblioteka: `uv add nazwa`, potem commit `pyproject.toml` i `uv.lock`.
- Po `git pull` uruchom `uv sync`.