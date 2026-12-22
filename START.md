# START — Einstieg für jede Sitzung (Stand 21.12.2026)

**Gearbeitet wird nur noch auf `main`.** Alle früheren Branches sind zusammengeführt und bleiben als Archiv stehen.
Abgeschlossene Zwischenstände liegen auf dem Branch `archiv/zwischenstaende-2026-10-14`; die Ergebnisse selbst bleiben in `main`.

## 1. Lesereihenfolge
1. `CLAUDE.md`: Regeln (Deutsch, kurz, Opus plant/Sonnet führt aus, Commits nur unter Maltes Namen).
2. **Diese Datei.**
3. Neuestes Handover: `INSTITUT/HANDOVER_2026-12-21.md`.
4. `INSTITUT/UEBERGABE.md` §2–3: Vorgaben und Protokollregeln (verbindlich).
5. `INSTITUT/PLAN_2026-12-10_gesamt.md`; Vorrang haben `INSTITUT/ENTSCHEIDUNGEN_2026-12-09.md`, `INSTITUT/METHODIK.md`, `VORHABEN/QIRE_EDGE.md`.
6. Bei Bedarf: `INSTITUT/BEWERTUNGSPROTOKOLL_V2.md` (Entwurf), `INSTITUT/KERNAUSSAGE_2026-11-15.md`.

## 2. Wo was liegt
| Ordner | Inhalt |
|---|---|
| `INSTITUT/` | Forschungsinstitut: `direktor.py`, `abteilungen/`, `agenda.json`, `LABORBUCH.md`, `FEHLERBUCH.md`, `ergebnisse/`, `seeds.json`, `labor/` (gemeinsam, statistik, training, abbildungen, laufstatus) |
| `INSTITUT/erkundung/` | Erkundungsläufe (Welle 2/3, Phase 2) mit Audits |
| `INSTITUT/ideen_folien/` | 183 Ideen (`IDEEN_QIRE.pptx`), `TRIAGE.md` |
| `MPI/station/` | Raven-Station: Job-Ordner, Auswerteskripte, `NAECHSTE_SCHRITTE.md` |
| `VORHABEN/` | Flaggschiff QIRE-LM, QIRE Edge, Großmodell auf dem Pi 5 |
| `IDEEN_KI/` | lokale Ideen-KI (llama.cpp, Stufe S1 gebaut, M0-Messung am PC steht aus) |
| `JUGEND_FORSCHT/` | Gliederung, Jury-Übung, Zeitleiste, Veröffentlichungsplan (DOI), Befund-Dashboard |
| `LITERATUR/` | `literatur.bib`, `notizen.md`, `neuheit_index.json` (aus `quellen_daten.py` erzeugt) |
| `WERKSTATT/` | lokale Worker, Routine-Worker, GPU-Sperre |
| `MPI/` | Slurm-Vorlagen und Anleitung für den MPI-Zugang |
| `werkzeuge/`, `tests/`, `.github/` | Seed-Prüfung, FEHLERBUCH-Lint, Zahlen-Audit, Pre-commit-Hook, pytest, CI |
| `UEBERARBEITUNG_2026-09-23/`, `A/`, `B/` | ältere Vorarbeit (Projekt A/B, Chatbot-Adapter T-00x, Q-020) |

## 3. Wichtige Befehle
```bash
cd INSTITUT
python direktor.py status | offen | vortest | lauf <ID> | warte <ID> | neu I-0xx
python ../werkzeuge/seeds_pruefen.py --neu 2100 2119   # Seed-Block vor dem Rechnen prüfen
cd .. && python -m pytest -m "not langsam"             # alle schnellen Tests
bash werkzeuge/hooks_installieren.sh                   # einmalig: Vorregistrierungs-Hook (Windows: .cmd)
IDEEN_KI/start.cmd  /  IDEEN_KI/stopp.cmd [/hart]      # Ideen-KI (siehe IDEEN_KI/README.md)
```

## 4. Offen (Stand 21.12.)
Einzelheiten: `INSTITUT/HANDOVER_2026-12-21.md`.
- **Malte entscheidet:** Protokoll v2 verbindlich? Startsignal für die Raven-Jobs? 7B-Skalenpunkt? Strommessgerät für den Pi.
- **Raven:** `vorbereiten_login.sh` auf dem Login-Knoten ausführen; Ergebnisse von `pruefstand_v2_rotation` ins Repo holen. Empfohlen: skala → w14 → born_stufeA → w06 → cluster3 → w12.
- **In Arbeit:** Prüfstand `INSTITUT/labor/qire_bausteine/pruefstand.py`; Literaturprüfung `LITERATUR/KERNQUELLEN_GEPRUEFT.md`.
- **Schriftliche Arbeit:** Abgabe Mitte Januar 2027 (Stand in `JUGEND_FORSCHT/arbeit/`).
- **Stand unbekannt, Malte fragen:** Anmeldung (Frist 30.11.), M0 Ideen-KI, Hook-Installation, T-006 `qire_L10_600`.
- Vorregistrierte Läufe und Rechnungen erst nach Maltes Startsignal.

## 5. Bekannte Mängel (aus der Endkontrolle 14.10., nicht behoben, weil Ergebnisse festgeschrieben sind)
- `abteilungen/struktur_aequivalenz.py` (I-038): Der einseitige Wilcoxon-Test liefert in Gegenrichtung einen zu kleinen p-Wert. In Datenrichtung ist er korrekt.
- `abteilungen/mnist100.py`: Funktionen sind mehrfach definiert, die toten Fassungen sind teils kaputt (die letzte läuft).
- `skalierung_n10.py` (`WT`) und `struktur_gross.py` (`netz`) enthalten je einen undefinierten Namen; die Laufzeitwirkung ist ungeprüft.
- I-015-hybrid und I-024 teilen die MNIST-Seeds 100–109; I-015-hybrid war als „frisch“ vorregistriert.
- Der `ternaer`-Vortest schlägt fehl, weil seine Seeds inzwischen anderweitig belegt sind (xfail).
- Literatur-Abdeckungstest: seit 15.11. wieder grün (230 arXiv-IDs per arXiv-API nachgetragen, Status „nur Titel“, nicht gelesen).
- Frische Umgebung: ohne `pip install qiskit` scheitern 5 Vortests und 2 Statistik-Tests (Importfehler, kein Codefehler); Details in `INSTITUT/TESTS_2026-11-15.md`.
- Lint: 52 Warnungen in Altmodulen (`python werkzeuge/fehlerbuch_lint.py`).
