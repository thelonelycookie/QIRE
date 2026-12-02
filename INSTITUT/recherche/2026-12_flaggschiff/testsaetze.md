# Deutsche Testsätze für Perplexität und kleine Aufgaben

Abruf aller Angaben: 02.12.2026. „zu prüfen“ = nicht belegt gefunden.

## 0. Kontaminationsgrundlage (LLäMmlein-Training)
- Trainingsdaten: deutscher Teil von RedPajama-V2 (Common-Crawl-Schnappschüsse; Beispiel-IDs 2014-35 bis 2023-14; head+middle-Qualität, absatzweise entdoppelt, Token-Wort-Filter). Quellen: https://arxiv.org/html/2411.11171 ; https://huggingface.co/datasets/togethercomputer/RedPajama-Data-V2 ; https://huggingface.co/LSX-UniWue/LLaMmlein_120M
- Folge: Alles, was 2014 bis Anfang 2023 öffentlich im Netz stand (Wikipedia-Seiten, Nachrichten, Foren), kann im Training vorkommen. Wikipedia-Artikel sind sehr wahrscheinlich enthalten (RPv2 enthält sogar Wikipedia-Ähnlichkeitssignale: `rps_doc_wikipedia_importance`). Das Paper nennt keinen Dekontaminierungsschritt gegen Testsätze (zu prüfen im Volltext, ich habe die letzten 9 000 Zeichen des HTML nicht gelesen).
- Das Paper selbst meldet **keine** Perplexität der Endmodelle (nur SuperGLEBer und lm-evaluation-harness-de).
- Bei Qwen/Gemma/SmolLM sind Trainingsdaten nicht offen: Kontamination unbekannt.
- Folgerung: Für Vergleichbarkeit wichtiger als Sauberkeit ist, dass **alle** Modelle auf demselben Text gemessen werden; Kontamination begünstigt LLäMmlein (Lehrer und Gegner) und eher nicht QIRE-LM, ist also ein konservativer Fehler für Stufe 1/2. Trotzdem eine kontaminationsarme Testmenge zusätzlich (siehe Empfehlung).

## 1. Perplexität (Textkorpora)

| Datensatz | Lizenz | Größe | Kontaminationsrisiko | Quelle |
|---|---|---|---|---|
| Wikipedia-de (wikimedia/wikipedia, 20231101.de) | CC BY-SA 3.0 und GFDL | 2 845 308 Artikel, 9,62 GB Text, 5,77 GB Download (Parquet) | **hoch**: Dump nach RPv2-Ende, aber Inhalte großteils schon früher im Netz und in Crawls | https://huggingface.co/datasets/wikimedia/wikipedia ; https://huggingface.co/api/datasets/wikimedia/wikipedia?blobs=true |
| Wikipedia-de, **neue Artikel/Revisionen nach Trainingsende** (eigener Schnitt aus aktuellem Dump 2026, z. B. nur Artikel mit Erstellungsdatum nach 2024-01) | wie oben | selbst festlegen (wenige MB genügen) | **niedrig** für LLäMmlein (RPv2 endet 2023-14); Aufwand: Dump https://dumps.wikimedia.org/dewiki/ mit Metadaten filtern (zu prüfen) | – |
| FineWeb-2 `deu_Latn` (train/test) | ODC-By 1.0 | Größe nicht abgerufen (zu prüfen) | mittel: Common Crawl, Schnappschüsse überlappen mit RPv2 | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |
| CulturaX-de | folgt mC4 und OSCAR (gated, Zustimmung nötig) | 420,0 Mio. Dokumente, 357,0 Mrd. Token (Deutsch) | hoch (Common Crawl bis 2023) | https://huggingface.co/datasets/uonlp/CulturaX |
| OSCAR-2301-de | gated; Lizenzbedingungen zu prüfen (CulturaX verweist auf die OSCAR-23.01-Lizenzseite) | groß, zu prüfen | hoch | https://huggingface.co/oscar-corpus (nicht abgerufen) |
| RedPajama-V2-de (heldout) | Common Crawl Terms of Use | ca. 3,0 Bio. Token (head_middle, entdoppelt) | **Trainingsdaten von LLäMmlein selbst**: nur mit absichtlich zurückgehaltenen Schnipseln brauchbar | https://huggingface.co/datasets/togethercomputer/RedPajama-Data-V2 |
| LLäMmlein-Dataset | siehe Karte (zu prüfen) | zu prüfen | = Trainingsdaten | https://huggingface.co/datasets/LSX-UniWue/LLaMmlein-Dataset |

## 2. Kleine Aufgaben

| Datensatz | Aufgabe | Lizenz | Größe | Kontamination | Quelle |
|---|---|---|---|---|---|
| LAMBADA-de (EleutherAI/lambada_openai, Konfiguration `de`) | letztes Wort vorhersagen (maschinenübersetzt) | MIT | 5 153 Beispiele, 1,9 MB | niedrig/mittel (Roman-Textquellen, Übersetzung); Übersetzungsqualität begrenzt | https://huggingface.co/api/datasets/EleutherAI/lambada_openai |
| HellaSwag-de (LeoLM/HellaSwag_de) | Satzvervollständigung, 4 Optionen | Lizenz auf der Karte nicht angegeben (zu prüfen; Original MIT) | 1 000 Train + 10 042 Validation, ca. 33 MB, Übersetzungsmethode nicht genannt | mittel (Quelle ActivityNet/WikiHow, überlappt Web) | https://huggingface.co/datasets/LeoLM/HellaSwag_de |
| EU20-HellaSwag/ARC/MMLU/TruthfulQA (openGPT-X) | übersetzte Benchmarks, 21 Sprachen | MIT (hellaswagx), 279 MB | Sprachliste/Split nicht auf Seite, zu prüfen | wie Originale | https://huggingface.co/datasets/openGPT-X/hellaswagx ; https://arxiv.org/abs/2410.08928 |
| lm-evaluation-harness-de (LLäMmlein-Paper: ARC-C-de, MMLU-de, HellaSwag-de, TruthfulQA-de) | Mehrfachwahl | Aufgabenliste der Repo-Seite nicht abrufbar, zu prüfen | – | wie Originale | https://github.com/bjoernpl/lm-evaluation-harness-de ; https://arxiv.org/html/2411.11171 |
| Belebele `deu_Latn` | Leseverständnis, 4 Optionen | CC BY-SA 4.0 | 900 Zeilen (Test) | niedrig (Flores-Passagen, neu verfasste Fragen) | https://huggingface.co/datasets/facebook/belebele |
| GermanQuAD | extraktive Frage-Antwort (feinabgestimmt nötig, für Basis-LM schwach) | CC BY 4.0 | 11 518 Train-/2 204 Test-Fragen auf deutscher Wikipedia | **hoch** (Wikipedia) | https://huggingface.co/datasets/deepset/germanquad |
| SuperGLEBer (29 Aufgaben; NAACL 2024) | Klassifikation, Sequenzmarkierung, Ähnlichkeit, QA; für Encoder und Decoder (Feinabstimmung je Aufgabe) | Lizenz je Teilsatz verschieden, Seite ohne Angabe (zu prüfen) | 29 Aufgaben; für ein 240-MB-Modell zu aufwendig, Raven-GPU nötig | gemischt | https://github.com/LSX-UniWue/SuperGLEBer ; https://aclanthology.org/2024.naacl-long.438/ |

Hinweis zu Mehrfachwahl-Aufgaben: Bei 120–300 M Parametern liegen Genauigkeiten nah an Zufall (z. B. Gemma-3-270m HellaSwag 40,9 % englisch, ARC-c 29,0 %; Quelle https://huggingface.co/google/gemma-3-270m). Sie trennen Modelle schlecht; Perplexität ist die empfindlichere Größe.

## 3. Empfehlung für I-052 / I-055
**I-052 (Hadamard-2-Bit, Tuning-Phase):**
- Haupt-Maß: Bits pro Byte auf einem festen, vorab per Hash festgelegten Satz aus Wikipedia-de 20231101 (z. B. 2 Mio. Zeichen, Absätze, Auswahl nach deterministischem Zufall; Hälfte für Heilung/Kalibrierung getrennt von der Messhälfte). Tuning-Seeds nutzen. Bekanntes Risiko Kontamination wird offengelegt.
- Kalibrierdaten nie aus der Messmenge.

**I-055 (Hauptmessung, vorab festschreiben):**
1. Perplexität in **Bits pro Byte** (vergleichbar über Tokenizer) auf: (a) Wikipedia-de 20231101, fester Satz; (b) neuer Wikipedia-Schnitt nach 2024 als kontaminationsarme Kontrolle; (c) FineWeb-2 deu_Latn Test (oder CulturaX-Stichprobe) als Web-Text. Reihenfolge der Modelle unter (a) und (b) müssen übereinstimmen, sonst Kontaminationsverdacht melden.
2. Kleine Aufgaben, wenige und vorab genannt: LAMBADA-de (Genauigkeit des letzten Wortes), HellaSwag-de (acc_norm), Belebele-de (Vorsicht: bei <500 M nahe Zufall, nur als Nebenbefund).
3. SuperGLEBer und GermanQuAD nicht in I-055 (Feinabstimmung, zu aufwendig, Wikipedia-Überlappung); höchstens ein SuperGLEBer-Teilsatz in der Papier-Diskussion.
4. Zu klären vor Registrierung: Lizenz HellaSwag-de, ob LLäMmlein Test-Dekontaminierung betrieb (Volltext §Daten), Tokenizer-Dateien in der Größe zählen oder nicht.
