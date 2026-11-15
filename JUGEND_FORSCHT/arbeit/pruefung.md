# Prüfung des Rohentwurfs (Jury-Sicht)

*Stand 15.11.2026. Geprüft: `titel.md`, `kap01`–`kap11`, `quellen.md` (mit Unterstützungsleistungen), `abbildungen.md`, alle sieben PNGs, das gebaute PDF (20 Seiten, als Bild angesehen). Abgleich mit `befunde.md`, `audit.md`, einzelnen Ergebnis-JSONs und Modulköpfen. Rolle: Bundesjury Mathematik/Informatik plus ML-Professor. Kapiteldateien wurden nicht geändert.*

---

## 1. Gesamturteil

Methodisch ist die Arbeit für Jugend forscht außergewöhnlich: Vorregistrierung, Negativ- und Positivkontrollen, Äquivalenztests, Tuning-Seeds und offen zurückgenommene eigene Deutungen kommen auf Bundesebene selten vor. Als Text wirkt sie aber noch wie ein Laborbericht für Eingeweihte: 76 Lauf-Kennungen, Code-Kürzel und Rohlabels, Pflichtteile fehlen (Kurzfassung, Projektüberblick, Inhaltsverzeichnis), die Leitfrage wird im Fazit nicht ausdrücklich beantwortet, und der Eigenanteil des Verfassers ist neben dem offen genannten KI-Anteil kaum zu erkennen. Einschätzung im jetzigen Zustand, als schriftliche Note etwa **2+ (gut)**. **Regional:** sehr gute Chance auf den Regionalsieg. **Land:** Platz 1 bis 3 wahrscheinlich, den Landessieg entscheidet das Gespräch zum Eigenanteil. **Bund:** in dieser Fassung ein Platz im Mittelfeld oder ein Sonderpreis. Für einen Bundespreis braucht es die Korrekturen 1 bis 6 aus §3 und einen klar formulierten, übertragbaren Erkenntnisgewinn.

---

## 2. Bewertung nach den Jugend-forscht-Kriterien (1 = schwach, 5 = herausragend)

Grundlage: Kurzkriterien der Jury (Eigenanteil, wissenschaftliche Exzellenz, Präsentation) und Leitfaden zur schriftlichen Arbeit, wie in `07_schriftliche_arbeit_jury.md` §1.1–1.2 zusammengefasst. Hier feiner aufgeteilt.

| Kriterium | Punkte | Begründung |
|---|---|---|
| Fragestellung, Hypothesen | 3 | Die Leitfrage (Kap. 1) ist doppelt gebaut („wie viel Struktur und wie viel Quanten-Anleihe … und hält das gegen …“) und nennt drei Ressourcen (Parameter, Bytes, Rechenschritte), die später nicht einzeln beantwortet werden. Die Teilfragen sind gut, aber ohne erwartete Ergebnisse (der Leitfaden verlangt Hypothesen). Kap. 10 hängt an keiner Teilfrage. |
| Eigenanteil (sichtbar im Text) | 2 | Kap. 4.7: „Programmcode, Literaturarbeit und Rechnungen entstanden mit KI-Assistenz“, die Textentwürfe stammen laut Unterstützungsleistungen von der KI, in Kap. 3.5 steht „wir/unsere“. Kein Absatz zeigt, was Malte selbst entschieden, erkannt oder verworfen hat. Die Unterstützungsleistungen bestehen noch aus [LÜCKE]-Feldern. |
| Methodik, Versuchsplanung | 5 | Vorregistrierung mit Pre-commit-Hook, NK/PK, TOST, Holm, Tuning- und Mess-Seeds getrennt, Lernrate je Arm, mehrere Trainingslängen. Das ist Hochschulniveau. |
| Fairness der Vergleiche | 4 | Der Anspruch ist vorbildlich (Kap. 4.4, I-039-v2, I-045-v4/v5, I-046-v2). Im Text werden faire und unfaire Vergleiche aber gleich stark gezeigt (Abb. 4a, Abb. 6, „86-mal weniger“). Parameterzahlen der Gegner fehlen oft. |
| Statistik, Ergebnisdarstellung | 3 | KI und gepaarte Tests sind sauber. Die Testbeschreibung (Kap. 4.5) widerspricht aber den Sprachmodell-Läufen. „±“ ist ohne Bedeutung angegeben, „gleichwertig“ steht neben Intervallen, die die Null ausschließen, ein Spearman-ρ = 0,7 wird als „sagt nicht voraus“ verkauft. Viele Rohlabels (H0/HU, STRUKTUR_HAELT). |
| Erkenntnisgewinn (Fachgebiet M/I) | 3 | Der Beitrag ist eine Kartierung („wann trägt feste Mischung“) mit vielen ehrlichen Nullbefunden. Die Arbeit verkauft sich unter Wert („keine neue Methode“) und bietet keine eigene mathematische Erklärung. Der Fachgebietstext verlangt einen „hinreichend substanziellen Erkenntnisgewinn“. |
| Selbstkritik, Fehlerquellen | 5 | Kap. 8.2 und 11.2 (zwei zurückgenommene Deutungen), Offenlegungen in 4.6, Vorbehalte je Befund. Das stärkste Kapitel der Arbeit. |
| Stand der Forschung | 4 | Fastfood, QuIP#, Primer, Dequantisierung sind gut eingeordnet. Es fehlt die naheliegendste Referenz, Random Features (Rahimi und Recht 2007). Viele [PLATZHALTER]-Quellen, nur fünf Volltexte. |
| Verständlichkeit für Nicht-Experten | 2 | Kap. 1 ist gut lesbar. Ab Kap. 4 ist der Text dicht mit Kennungen, Kürzeln (Sz, D_z2, Df_z2, cliff0, ternaer8_quad) und unerklärten Fachwörtern (pp, Seed, TOST, Holm, bpc, FFN, FLOPs, LoRA, Holevo, Pareto, Frühregime, Hourglass + LRU, Tensornetz, Givens, Cayley, Pixel-Softmax). |
| Abbildungen | 3 | Sauber erzeugt, Okabe-Ito-Farben, KI-Balken. Im PDF aber nur 8 cm breit (Schrift ≈ 7 pt), Abb. 4a und Abb. 6 zeigen die unfairen Vergleiche, Abb. 7b sagt „16 Seeds“ statt 8, Abb. 4b mischt zwei Messreihen. |
| Formalia | 2 | Es fehlen Projektüberblick, Inhaltsverzeichnis, fachliche Kurzfassung und eine Übersichtstabelle. Platzhalter im Text, Bildunterschriften in 9,5 pt (Mindestgröße 10 pt), Seitenrand links/rechts ≈ 2,45 cm (Mindestmaß 2,5 cm), 71 Leerzeichen vor Satzzeichen. Keine Weblinks im Fließtext (gut). |
| Aufwand, Umfang | 5 | 56 abgeschlossene Läufe, Rechnungen auf Cluster und PC. Eher zu viel Stoff für 15 Seiten. |

---

## 3. Die 10 wichtigsten Schwächen (nach Gewicht)

### S1. Eigenanteil im Text nicht erkennbar (Kriterium Nr. 1 der Jury)
**Stelle:** `kap04_methode.md` §4.7 „Eigenanteil und Hilfsmittel“; `kap03_literatur.md` §3.5 („unserer Literatursuche … fanden wir … Wir behaupten“); `quellen.md` Unterstützungsleistungen (nur [LÜCKE]); Rechenzeit: §4.7 und die Unterstützungsleistungen nennen Raven nur für I-043-1B, laut `befunde.md` liefen aber auch I-044-v4, I-045-v3/v4/v5, I-046-v2, I-047, I-048, I-049 und T-ternaer-butterfly auf Raven.
**Vorschlag:**
- §4.7 durch einen eigenen Absatz „Was ich selbst gemacht habe“ ersetzen, mit 4 bis 6 **konkreten, wahren** Entscheidungen aus dem Laborbuch. Muster (nur übernehmen, was zutrifft): „Ich habe bemerkt, dass der +5,61-pp-Vorsprung (I-039) die Strukturbits nicht mitzählt, und I-039-v2 angesetzt.“ / „Ich habe die Deutung von I-044-v3 angezweifelt, weil die Lernraten nicht je Epochenzahl gesucht waren, und I-044-v4 geplant.“ / „Die Regel ‚Tuning-Seeds nie für Messungen‘ habe ich nach dem Rauchtest auf Seed 2020 eingeführt.“
- Eine kleine Tabelle „selbst / mit KI-Hilfe / fremd (Bibliothek, Basismodell)“ für Idee, Versuchsplan, Code, Auswertung, Text.
- Kap. 3.5 durchgehend in die Ich-Form setzen.
- Raven ehrlich und vollständig nennen: welche Läufe, wer den Zugang ermöglicht hat.

### S2. Roter Faden: Die Leitfrage wird nicht beantwortet, das Fazit behauptet zu viel
**Stelle:** Leitfrage in `kap01_frage.md`; `kap11_fazit.md` §11.4 („spart … ab mittleren Größen auch Rechenzeit“); `kap03_literatur.md` §3.5 („quanten-inspirierter Vorteil bei Parametern und Rechenaufwand“).
**Problem:** Die Leitfrage nennt Parameter, Bytes und Rechenschritte. Das Fazit sagt nichts zu Bytes, obwohl I-048 dort klar negativ ist (−2,758 pp Fashion, −1,686 bpc). Zur Rechenzeit sagt es „ja“, obwohl Fastfood im Sprachmodell bei gleichen Matmul-FLOPs verliert (I-045-v4) und die Torch-FWHT bei Batch 1 6,7- bis 8-mal langsamer läuft (befunde I-045-v5, LB 28.10.). Der Zeitgewinn stammt nur aus Einzelschicht-Messungen auf der CPU (I-041, I-042).
**Vorschlag:**
- Leitfrage verschlanken: „Wie viel Ressourcen (Parameter, Bytes, Rechenzeit) spart eine feste, quanten-inspirierte Mischung gegenüber fair eingestellten klassischen Schichten, und welcher Teil der Quanten-Anleihe ist dafür nötig?“ Dazu je Teilfrage eine erwartete Antwort (Hypothese).
- In §11.4 eine Antworttabelle einfügen:

| Ressource | Ergebnis | Belege |
|---|---|---|
| Parameter | ja, stark (feste Schicht ersetzt 16,8 Mio. Parameter, Kopf hinter CNN mit 49 k statt 4,2 Mio.) | I-042-r, I-044-v4 |
| Bytes (bei gleicher Speichergröße) | nein, ein kleines dichtes Modell ist gleich gut oder besser | I-048 |
| Rechenzeit | nur bei großen Einzelschichten auf der CPU (ab N ≥ 4096); im Sprachmodell bei gleichen FLOPs nein | I-041, I-042 H4; I-045-v4 |
| Quanten-Anleihe | nicht nötig: Mischung plus irgendeine Nichtlinearität reicht | I-038, I-039-v2, I-041 H3 |

- §11.4, zweiter Satz, neu: „Sie spart in passenden Aufgaben sehr viele Parameter. Rechenzeit spart sie nur bei großen Einzelschichten auf der CPU, Speicher bei gleicher Byte-Zahl gar nicht.“
- §3.5 Schluss: „… quanten-inspirierter Vorteil bei der Parameterzahl, kein Quantenvorteil.“

### S3. Für Nicht-Experten kaum lesbar (Kennungsflut, Kürzel, Jargon)
**Stelle:** ab `kap04_methode.md`, besonders §7.4 (cliff0, ternaer_quad, ternaer8_quad), §10.1 (Sz, D, D_gelu, D_z2, „Hourglass + LRU“, „Tensornetz“, „Matmul-FLOPs“), §9.3 (Givens, λ, „ZIELKONFLIKT_TRAINIERBAR“), §8.2 („STRUKTUR_HAELT“), §11.2 („Holevo-Wirkungsgrad“, in Kap. 9 nie eingeführt). Insgesamt 76 Lauf-Kennungen im Fließtext. In Kap. 2 fehlt, wie ein Bild überhaupt zu einem Quantenzustand wird (Amplitudenkodierung: 256 Pixel ↔ 8 Qubits).
**Vorschlag:**
- In Kap. 4 einen Kasten „Lesehilfe“ (≈ ⅓ Seite): pp = Prozentpunkte; Seed = Startwert des Zufallsgenerators, ein Seed = eine unabhängige Wiederholung; KI = Konfidenzintervall; TOST = Test auf Gleichwertigkeit; Holm = Korrektur für mehrere Tests; H1/H0/HU = bestätigt/widerlegt/unentschieden; bpc = Bit pro Zeichen; FLOPs = Rechenoperationen; FFN = Rechenblock im Sprachmodell; LoRA = Standardverfahren zum Nachtrainieren mit wenigen Parametern.
- Kennungen nur einmal je Abschnitt in Klammern, sonst sprechende Namen („der faire Bit-Vergleich“, „die Epochenreihe im CNN“). Rohlabels in Versalien streichen.
- Kürzel ersetzen: Sz → „Fastfood + z²“, D_z2 → „dicht + z²“, cliff0 → „Clifford-gerundete Zelle“, ternaer_quad → „ternäre Vollschicht“.
- §2.1 um zwei Sätze zur Amplitudenkodierung ergänzen: „Ein 16×16-Bild hat 256 Pixel; normiert man sie, kann man sie als Amplituden eines 8-Qubit-Zustands lesen (2⁸ = 256).“
- Unerklärte Nebenarme (Hourglass + LRU, Tensornetz, Givens, Cayley) streichen oder mit einem Halbsatz erklären.

### S4. Fairness im Text uneinheitlich: unfaire Zahlen stehen vorn
**Stelle:**
- `kap07_08.md` §8.2: „etwa 86-mal weniger Kopfparametern (49.162 gegen 4.239.370)“. Der große dichte Kopf ist laut Modulkopf `struktur_kopf_fair.py` selbst ein „schwacher Gegner“ (ohne Dropout und Weight Decay). Der lineare Kopf hat nur ≈ 10 k Parameter, der Strukturkopf ≈ 49 k. Der faire Gegner mit gleichem Budget ist Kklein (≈ 49,7 k): +0,59 pp.
- §7.2: Es fehlt die Angabe, dass die feste Schicht **0 trainierte Parameter** hat (JSON I-042-r `parameter`, Arm B = 0). Der dichte Gegner lief nur 5 Epochen mit Tuning auf einem Seed. Der Niedrigrang-Arm K (34.816 Parameter) erreichte nur 66,34 % und wird verschwiegen.
- §7.1 / I-039-v2: Schon der lineare Arm mit datengewählter Pixelgruppierung erreicht 79,4 %, der Arm Fastfood + |z| 80,65 % (`urteil["Z"]`). Die Gruppierung leistet also fast alles; das steht nicht im Text.
- Abb. 4a zeigt den unfairen I-039-Vergleich als Hauptbild, Abb. 6 die gelernte Basis mit 32.640 Parametern.
**Vorschlag:**
- Regel für den ganzen Text: Jeder Vergleich nennt die Parameter (oder Bytes) **beider** Seiten.
- §8.2 neu: „Gegen einen gleich großen dichten Kopf (≈ 49,7 k Parameter) liegt der Strukturkopf +0,59 pp vorn, gegen einen linearen Kopf (≈ 10 k) +0,96 pp; den großen dichten Kopf (4,2 Mio., unregularisiert) nenne ich nur als Brücke zu I-044-r.“
- §7.2: „Die feste Schicht hat keine trainierten Parameter; trainiert wird nur der gemeinsame Ausgabekopf.“ Dazu der Vorbehalt „5 Epochen, Lernrate auf einem Seed gesucht; der Niedrigrang-Gegner (66 %) war vermutlich schlecht eingestellt und zählt nicht“.
- §7.1 ergänzen: „Schon eine lineare Schicht mit derselben Pixelgruppierung erreicht 79,4 %.“
- Abb. 4a durch I-039-v2 ersetzen (alle Arme mit gleichem Bitbudget). In Abb. 6 die Arme mit 384 Parametern aus I-046-v2 eintragen (ff25 94,57 %/0,236 Bit, ff100 94,06 %/0,335 Bit).

### S5. Statistik-Darstellung widersprüchlich oder missverständlich
**Stelle:**
- `kap04_methode.md` §4.5: „Exakter Wilcoxon … nie asymptotisch; der kleinste p-Wert ist 2/2ⁿ“. Die Sprachmodell-Läufe nutzen laut Modul `struktur_sprache.py` einen **einseitigen gepaarten t-Test**. Kap. 10.1 nennt Holm-p 9,87·10⁻⁵ bei n = 10, mit exaktem Wilcoxon wäre das Minimum 2/1024 ≈ 0,002. Ein Juror mit Statistikkenntnis sieht diesen Widerspruch sofort.
- §7.1 „80,46 ± 0,81 %“: Was ist das „±“ (Standardabweichung oder Intervall)?
- §5.2/5.3 und §11.1: „gleichwertig“ und „Gelernte Winkel tragen nichts Messbares“, obwohl das Intervall auf MNIST [+0,05; +0,31] die Null ausschließt. Der Unterschied ist also messbar, nur praktisch bedeutungslos.
- §9.2: „η sagt den Schussbedarf nicht voraus (ρ = 0,7, p = 0,9333, H0)“. Leser verstehen ρ = 0,7 als starken Zusammenhang.
- Mehrfachtests: Holm wirkt nur innerhalb eines Laufs. Über rund 60 Läufe hinweg wird nichts gesagt.
**Vorschlag:**
- §4.5 neu: „Welcher Test gilt, steht in der Vorregistrierung: exakter Wilcoxon-Test (Bildläufe), einseitiger gepaarter t-Test (Sprachmodell, I-042 mit n = 5).“
- Einmal erklären: „Gleichwertig heißt: das 90-%-Intervall liegt ganz im Band ±0,5 pp. Das entspricht einem TOST mit 5 % Irrtumswahrscheinlichkeit.“
- §5.3: „Gelernte Winkel bringen höchstens +0,2 pp, also innerhalb der vorab festgelegten Grenze praktisch nichts, bei 2602 zusätzlichen Parametern.“
- §9.2: „Erwartet war: höherer Wirkungsgrad, weniger Schüsse (negativer Zusammenhang). Gemessen wurde bei nur 5 Armen ρ = +0,7, also die Gegenrichtung; einseitiges p = 0,93.“
- In §4.5 ein Satz zur Mehrfachtestung: „Konfirmatorisch ist nur, was vorab je Lauf angemeldet war; Befunde aus verschiedenen Läufen zähle ich erst, wenn sie repliziert sind (z. B. I-042 → I-042-r, I-044-v2 → v4).“

### S6. Pflichtteile und Seitenbudget
**Stelle:** Gesamtdokument (`bau.py`-Reihenfolge), `kap07_08.md` §7.4 und `kap11_fazit.md` §11.4 (Platzhalter), `quellen.md`.
**Befund:** Es fehlen Projektüberblick (6–8 Sätze, allgemeinverständlich), Inhaltsverzeichnis und fachliche Kurzfassung. Der Textteil (PDF S. 2–16) füllt schon ≈ 14,3 Seiten; Kurzfassung, Lesehilfe und Übersichtstabelle kommen noch dazu. Bildunterschriften und Tabellen sind 9,5 pt (Mindestgröße 10 pt), der Rand links/rechts ≈ 2,45 cm (Mindestmaß 2,5 cm). Zwei rote Platzhalter (I-050/I-051) stehen im Text.
**Vorschlag:**
- Platz schaffen (≈ 1,2 Seiten): §6.4 auf zwei Sätze mit Verweis auf Kap. 10 kürzen (doppelt zu §10.1). §7.4 (T-ternaer) auf einen Satz. §9.1 (I-008) auf einen Satz. Werkzeugtabelle in §4.7 streichen, die Werkzeuge in einem Satz nennen. In §2.4 E8/Viazovska kürzen. §10.2 (T-006) auf drei Sätze.
- Ergänzen: Projektüberblick, Inhaltsverzeichnis, Kurzfassung (≈ ½ Seite) und eine Übersichtstabelle am Anfang von Kap. 5 („Teilfrage – Hypothese – Ergebnis – Urteil“, ≈ ½ Seite).
- `bau.py`: `@page { size: A4; margin: 2.5cm 2.5cm 2cm 2.5cm; }`, `figcaption` und `table` auf 10 pt.
- Platzhalter I-050/I-051 entfernen, falls die Ergebnisse bis zur Abgabe nicht im Repo sind.

### S7. Widersprüche zwischen Kapiteln
**Stelle und Vorschlag:**
- §4.2 „Messläufe nutzen Seeds ab 2000 … Ein Seed wird nur einmal vergeben“, aber I-005-v2 (300–349), I-008, T-ternaer (310–319, **überschneidet sich mit I-005-v2 Fashion 310–319**) und T-006 (60001–60008) zitiert der Text als Belege. → „Die Regel gilt seit Oktober 2026; ältere Läufe (Magie-Linie, T-ternaer, T-006) haben eigene Bereiche, T-ternaer überschneidet sich mit I-005-v2 (anderer Datensatz).“
- §4.3 „Mittel in 0,05 bis 0,15“ gegen §7.3 „geprüft wird nur eine obere Schwelle“ (I-048). → Eine der beiden Aussagen angleichen (I-048 prüft nur die Obergrenze 14 %).
- §4.6 „Alle Bilder sind 16×16 oder auf 32×32 hochskaliert“, aber CIFAR-10 ist nativ 32×32 und die Ziffern in §9.1 haben 8×8. → Wortlaut siehe §5.
- §3.5 und §11.4 (Rechenaufwand) gegen §10.1 „bei gleichen Matmul-FLOPs unterlegen“ → siehe S2.
- Abb. 7b: Achse im PNG „16 Seeds“, Unterschrift „8 Seeds“ (JSON: 2840–2847 = 8). `abbildungen.md` §3 sagt ebenfalls „16 Seeds“. → `erzeuge.py` und `abbildungen.md` korrigieren.
- §3.4 „Huang u. a. (2021)“ (fehlt im Quellenverzeichnis) und §9.4 „Huang u. a. 2022“ (andere Arbeit): beide vollständig belegen und unterscheidbar machen.
- §4.7 / Unterstützungsleistungen: Raven „für I-043-1B“, tatsächlich für neun weitere Läufe → siehe S1.

### S8. Erkenntnisgewinn unter Wert verkauft, mathematischer Kern fehlt
**Stelle:** `kap01_frage.md` („Neu erfinden will ich sie nicht“), `kap03_literatur.md` §3.5, `kap06` §6.5 und §8.1 („Das ist eine Deutung, kein Test“), §11.4.
**Problem:** Für Mathematik/Informatik reicht „ich habe fair gemessen“ auf Bundesebene knapp nicht. Die Arbeit hat aber übertragbare Regeln und eine erklärbare Mathematik, die sie nicht ausspricht. Random Features (Rahimi und Recht 2007), die direkte Vorstufe von „feste Mischung + Nichtlinearität + trainierter Kopf“, wird nicht zitiert.
**Vorschlag:**
- In §11.4 drei „Faustregeln“ als Beitrag formulieren: (1) Feste Mischung ersetzt eine erste dichte Schicht, wenn die Eingabe global strukturiert ist (MNIST, Fashion), nicht bei lokal aufgebauten Farbbildern (CIFAR-Rohpixel). (2) Hinter gelernten Merkmalen hält sie auch bei gleichem Parameterbudget. (3) Welche Nichtlinearität folgt, ist zweitrangig. Born-Quadrat, |z| und ReLU² liegen nah beieinander.
- In §6.5 eine kurze Rechnung als eigene mathematische Erklärung: Für eine Zufallsrichtung w ~ N(0, I) gilt E[(w·x)²(w·y)²] = ‖x‖²‖y‖² + 2(x·y)². Mischung plus Quadrat erzeugt also Zufallsmerkmale eines quadratischen Kerns. Das erklärt, warum die genaue Mischung egal ist (Kap. 5) und warum eine andere gerade Nichtlinearität wie |z| ähnlich wirkt (Kap. 6). Einordnen mit Rahimi und Recht 2007 und Ohana u. a. 2020.
- Die Lokalitäts-Deutung in §8.1 als offene, prüfbare Hypothese formulieren (Ausblick: blockweise statt globale Mischung).

### S9. Gewichtung und Struktur: Stärkstes positives Ergebnis versteckt, Nebenlinien nehmen Platz
**Stelle:** `kap07_08.md` Kap. 8 („Grenzen der Struktur“) enthält mit I-044-v4 den ersten gesicherten positiven Strukturbefund bei vollem Training (befunde §3.3). §6.4 wiederholt §10.1. §7.4, §9.1, §10.2 und der Magie-Absatz in §11.2 sind Nebenlinien ohne Folgen fürs Fazit.
**Vorschlag:**
- Kap. 8 umbenennen in „Wo die Struktur trägt und wo nicht“ und mit dem positiven Befund aus §8.2 beginnen; CIFAR-Rohpixel folgen als Grenze.
- Ergebniskapitel einheitlich gliedern: Frage – Aufbau (2 Zeilen) – Ergebnis mit Abbildung – Urteil (bestätigt/widerlegt/offen). Die Kapitel 5 und 6 tun das schon, Kapitel 7 bis 10 noch nicht.
- Kap. 10 (Sprachmodell) zu einer Teilfrage 3b machen („Gilt das auch im Sprachmodell?“), damit es an der Leitfrage hängt.

### S10. Abbildungsqualität
**Stelle:** `bau.py` (`figure { width: 8cm }`), `abbildungen/erzeuge.py`, Abb. 1, 4, 6, 7.
**Befund:** Bei 8 cm Breite wird die 8-pt-Schrift auf ≈ 7 pt verkleinert und ist ausgedruckt kaum lesbar. Abb. 4 stapelt zwei unabhängige Bilder (Genauigkeit I-039 und Zeit I-041), deren Zeitwerte nicht zu den Textwerten (I-042) passen. In Abb. 6 überlappen die λ-Beschriftungen. Abb. 1 enthält Jargon („TOST ±0,5 pp“, „I-038“). Abb. 3 zeigt nur 16×16 (I-041/I-042 fehlen, steht so in `abbildungen.md`).
**Vorschlag:**
- Abbildungen auf 12–14 cm Breite oder zweispaltig nebeneinander, Achsenschrift ≥ 8 pt im Druck.
- Abb. 4b entweder auf die I-042-Daten umstellen (dann stimmt der Text) oder streichen und die Zahlen nur im Text nennen.
- Abb. 1: „gleichwertig (TOST ±0,5 pp)“ → „gleich gut (Unterschied < 0,5 Prozentpunkte)“.
- Abb. 6: λ-Beschriftungen bis auf λ = 0 und λ = 1 weglassen und die 384-Parameter-Arme ergänzen (S4).
- Jede Unterschrift beginnt mit der Aussage („Feste Mischung ist so gut wie gelernte …“), dann folgen die Details.

---

## 4. Zehn harte Jury-Fragen mit Antwortskizze

*Antworten nur aus `befunde.md` und den genannten JSON. Was Malte selbst beantworten muss, ist markiert.*

**F1. Deine gelernte Zelle mit 2602 Parametern ist so gut wie eine feste Matrix ohne Parameter. Was ist dann noch „Quanten“ an QIRE?**
Skizze: Nur die Rechenvorschrift: Mischung wie eine Hadamard-Lage, Auslese wie die Born-Regel. I-038 H-A/H-B/H-C: alle Differenzen ≤ 0,22 pp, gleichwertig im Band ±0,5 pp. Clifford-Schaltungen sind klassisch simulierbar (Gottesman–Knill). Deshalb „quanten-inspiriert“, kein Quantenvorteil. Der Wert der Arbeit liegt darin, das nachgewiesen zu haben, statt es zu behaupten.

**F2. Feste Zufallsschicht + Nichtlinearität + trainierter Kopf: Das sind Random Features von Rahimi und Recht (2007). Was ist dein Beitrag?**
Skizze: Zustimmen. Fastfood (2013) ist die schnelle Variante davon und zitiert. Beitrag: kontrollierter, vorregistrierter Vergleich, *wann* das trägt (Fashion 32×32 ja: +0,23 pp gegen 16,8 Mio. Parameter, I-042-r; CIFAR-Rohpixel nein: −6,33 pp; CNN-Kopf ja: +0,59 pp bei gleichem Budget, I-044-v4) und dass das Born-Quadrat dabei nichts Besonderes ist (I-038 H-G, I-039-v2, I-041 H3). Rahimi und Recht im Text nachtragen.

**F3. Dein Strukturkopf hat 49 k Parameter, der lineare Kopf 10 k. Ist +0,96 pp nicht einfach „mehr Parameter“?**
Skizze: Deshalb gibt es den Gegner mit gleichem Budget, Kklein (≈ 49,7 k): +0,59 pp [+0,39; +0,78], Holm-p 0,000176 (I-044-v4 H2). Grenzen: alle Arme wählen 48 Epochen (Rand des Gitters), ein Datensatz, keine Replikation.

**F4. In I-039-v2 erreicht schon ein *linearer* Arm mit deiner Pixelgruppierung 79,4 %, Fastfood + |z| sogar 80,65 %. Ist nicht die Gruppierung der eigentliche Trick?**
Skizze: Ja, weitgehend. I-039-v2 `urteil["Z"]`: k1_lin 79,4, k2_relu 79,8, k3_abs 80,65, b_ff 80,26 %. Ohne Gruppierung liegt das klassische Modell bei 75,0. Der Vorsprung kommt aus Gruppierung (850 Strukturbit) plus Mischung, nicht aus dem Quadrat. Genau deshalb steht in der Arbeit „110 Parameter“ nur mit Bit-Vorbehalt.

**F5. Der Niedrigrang-Gegner in I-042-r kommt auf Fashion nur auf 66 %. Ist das nicht ein schlecht eingestellter Strohmann?**
Skizze: Wahrscheinlich ja (`urteil["B-Fashion"]` K 66,34 %, nur 5 Epochen, Lernrate auf einem Seed gesucht, befunde I-042 „Einschränkungen“). Deshalb stützt sich die Aussage nur auf den Vergleich mit der dichten Schicht (+0,23 pp, nicht unterlegen, 15 Seeds), nicht auf Low-Rank. Ehrlicher nächster Schritt: Low-Rank mit gleicher Lernratensuche neu messen.

**F6. In Kap. 4 steht „exakter Wilcoxon, nie asymptotisch“, in Kap. 10 Holm-p 9,87·10⁻⁵ bei 10 Seeds. Mit exaktem Wilcoxon ist das unmöglich. Was gilt?**
Skizze: Die Sprachmodell-Läufe sind mit einseitigem gepaartem t-Test vorregistriert (Modulkopf `struktur_sprache.py`: „gepaarter t-Test n=10“). Kap. 4.5 beschreibt nur die Bildläufe. Der Fehler liegt in der Beschreibung, nicht in der Auswertung; der Text wird korrigiert.

**F7. Du schreibst, Fastfood spart Rechenzeit. Im Sprachmodell verliert es bei gleichen FLOPs. Was stimmt?**
Skizze: Beides, in unterschiedlichen Lagen. Einzelschicht auf der CPU, ein Thread: schneller ab N = 1024 (Batch 1), ab N ≥ 4096 3,6- bis 19-mal (Fashion, I-042 H4). Im Sprachmodell bei gleichen Matmul-FLOPs: −0,0808 bpc gegen dicht (I-045-v4 H1, H0). Bei ideal gleichen Operationen gewinnt Fastfood (I-045-v5), das ist aber eine Zählung, keine Zeit; die Torch-FWHT ist bei Batch 1 6,7- bis 8-mal langsamer (LB 28.10.). Ehrliche Aussage: Der Vorteil liegt beim Speicher, Zeit nur bei großen Einzelschichten.

**F8. Code, Literatur und Textentwürfe entstanden mit KI. Was genau ist deine Leistung? Erklär mir bitte `labor/statistik.py` ohne Hilfe.**
Skizze (**Malte füllt mit wahren Beispielen**): eigene Fragestellung und Entscheidungen. Belegen mit Laborbuch-Einträgen, z. B. Anlass und Plan für I-039-v2, I-042-r, I-044-v4 und I-045-v3 bis v5. Die Regeln (Vorregistrierung, Tuning- gegen Mess-Seeds, Negativkontrolle) erklären können; einen TOST an der Tafel vorrechnen. Zur KI-Nutzung offen stehen wie im KI-Leitbild verlangt.

**F9. Warum ±0,5 pp als Grenze? Und wenn das Intervall [+0,05; +0,31] die Null ausschließt, ist die gelernte Zelle doch besser?**
Skizze: Die Grenze wurde vor dem Lauf relativ zum erwarteten Effekt festgelegt (I-038; in I-039-v2 ±1 pp). Statistisch ist +0,18 pp erkennbar, praktisch bedeutungslos, und es kostet 2602 Parameter. Gegen Zufallswinkel +0,22, Fastfood-2 gegen Haar² +0,09 pp; bei 32×32 +0,07/+0,10 pp (I-041 H4). „Gleichwertig“ heißt: kein Unterschied, der die Grenze erreicht.

**F10. Warum versagt die feste Mischung auf CIFAR-Rohpixeln, hält aber als CNN-Kopf? Hast du deine Lokalitäts-Erklärung getestet?**
Skizze: Zahlen: −6,33 pp (I-042-r), mehr Schichten helfen nicht (I-044 H1 −5,63, H2 −1,50 pp). Hinter CNN-Merkmalen +0,96 pp gegen linear, +0,59 pp gegen gleich großen dichten Kopf (I-044-v4). Lokalität ist **ungetestete** Deutung (so im Text). Test-Vorschlag: blockweise statt globale Mischung, oder MNIST mit zufällig vertauschten Pixeln (globale Mischung sollte das nicht stören, ein CNN schon).

---

## 5. Schnelle Korrekturen (Datei: alt → neu)

| Datei | alt | neu |
|---|---|---|
| `bau.py` (Z. `vorbereiten`) | `re.sub(r"<!--.*?-->", "", text, flags=re.S)` | `re.sub(r"[ \t]*<!--.*?-->", "", text, flags=re.S)` (entfernt die 71 Leerzeichen vor Punkt und Komma im PDF, z. B. „Fashion ,“, „bestanden .“) |
| `bau.py` (CSS) | `@page { size: A4; }` | `@page { size: A4; margin: 2.5cm 2.5cm 2cm 2.5cm; }`; `figcaption`/`table` `font-size: 10pt` |
| `kap07_08.md`, `kap05_06.md` u. a. | Zahlen im Mathemodus, z. B. `$80{,}46 \pm 0{,}81\,\%$` (PDF: „80, 46“, „−2, 758“, Serifenschrift) | Zahlen als normalen Text: „80,46 ± 0,81 %“ |
| `kap01_frage.md` | „Ein Quantengatter wie das Hadamard-Gatter mischt alle Amplituden eines Zustands“ | „Eine Lage von Hadamard-Gattern auf allen Qubits mischt alle Amplituden eines Zustands“ |
| `kap03_literatur.md` §3.2 | „Text Classification with Born's Rule 2022“ | „Guidotti und Ferrara 2022“ |
| `kap03_literatur.md` §3.5 | „Nach unserer Literatursuche … fanden wir **nicht** … (unsere Messungen …“; „Wir behaupten“ | „Nach meiner Literatursuche … fand ich **nicht** … (meine Messungen …“; „Ich behaupte“ |
| `kap03_literatur.md` §3.5 | „quanten-inspirierter Vorteil bei Parametern und Rechenaufwand“ | „quanten-inspirierter Vorteil bei der Parameterzahl“ |
| `kap04_methode.md` §4.5 | „Exakter Wilcoxon-Vorzeichen-Rang-Test, nie asymptotisch“ | „Je nach Vorregistrierung exakter Wilcoxon-Test (Bildläufe) oder einseitiger gepaarter t-Test (Sprachmodell-Läufe, I-042)“ |
| `kap04_methode.md` §4.6 | „Alle Bilder sind 16×16 oder auf 32×32 hochskaliert.“ | „MNIST und Fashion-MNIST sind auf 16×16 verkleinert oder auf 32×32 umgerechnet; CIFAR-10 hat 32×32, die Ziffern in Kap. 9.1 8×8.“ |
| `kap04_methode.md` §4.6 | „Bekannte Mängel einzelner Altmodule stehen in `START.md` §5.“ | streichen (Repo-Datei, für die Jury unsichtbar) oder: „Zwei ältere Läufe der Magie-Linie teilen Seeds; sie tragen keine Kernaussage.“ |
| `kap04_methode.md` §4.6 | „stehen mit Lehre im `FEHLERBUCH.md`“ | „stehen mit Lehre in einem Fehlerbuch“ |
| `kap04_methode.md` §4.2 | „weil die einfache Suche mit zwei Seeds in einer Nacht dreimal kippte“ | „weil die gewählte Lernrate bei einer Suche mit nur zwei Seeds mehrfach wechselte“ |
| `kap04_methode.md` §4.4 | „gegen ein klassisches 118-Parameter-Modell“ | „gegen ein klassisches Modell mit 118 Parametern (Zelle: 110)“ |
| `kap04_methode.md` §4.7 | „der für den GPU-Lauf I-043-1B … vorbereitet und am 27.10.2026 getestet wurde“ | „auf dem ab Oktober die längeren Läufe liefen (u. a. I-044-v4, I-045-v3 bis v5, I-046-v2, I-047, I-048, I-049) und der GPU-Lauf I-043-1B gestartet wurde“ |
| `kap05_06.md` §5.3 | „Gelernte Winkel tragen nichts Messbares.“ | „Gelernte Winkel bringen höchstens +0,2 pp, innerhalb der vorab festgelegten Grenze also praktisch nichts.“ |
| `kap11_fazit.md` §11.1 (1) | „Die gelernten Quantenwinkel tragen nichts Messbares bei.“ | „Die gelernten Quantenwinkel bringen praktisch nichts (≤ 0,22 pp).“ |
| `kap07_08.md` §7.1 | „$80{,}46 \pm 0{,}81\,\%$“ | „80,46 ± 0,81 % (± = [Standardabweichung oder KI-Halbbreite, im JSON prüfen])“ |
| `kap07_08.md` §7.2 | „ersetzt die feste Schicht eine dichte mit 16.793.600 Parametern ohne Verlust“ | „ersetzt die feste Schicht (0 trainierte Parameter) eine dichte mit 16.793.600 Parametern ohne Verlust (5 Epochen)“ |
| `kap07_08.md` §7.3 | „jeweils H0“ | „jeweils widerlegt (H0)“ |
| `kap07_08.md` §8.2 | „(STRUKTUR_HAELT)“ | streichen |
| `kap07_08.md` §8.2 | „bei etwa 86-mal weniger Kopfparametern (49.162 gegen 4.239.370)“ | „mit etwa 86-mal weniger Kopfparametern als ein großer, unregularisierter dichter Kopf (49.162 gegen 4.239.370)“ |
| `kap07_08.md` §8.1 | „−1,50 pp im zweiten Vergleich“ | „−1,50 pp mit drei Strukturschichten gegen eine dichte Schicht“ (vorher in `struktur_*`/I-044 H2 prüfen) |
| `kap09_10.md` §9.2 | „(ρ = 0,7, p = 0,9333, H0) . (nur 5 Arme).“ | „(erwartet: negativer Zusammenhang; gemessen ρ = +0,7 bei nur 5 Armen, einseitiges p = 0,93).“ |
| `kap09_10.md` §9.3 | „(H1, ZIELKONFLIKT_TRAINIERBAR)“ | „(H1 bestätigt: der Zielkonflikt lässt sich durch Training verschieben)“ |
| `kap09_10.md` §9.4 | „sind es nur 25.000 Gatter, etwa 1.700-mal weniger“ | „sind es nur 25.000 Gatter, etwa 1.700-mal weniger als die 43 Mio. klassischen Schritte“ |
| `kap09_10.md` §9.4 | „(Huang u. a. 2022)“ | „(Huang, Broughton u. a. 2022)“, zur Unterscheidung von „Huang u. a. 2021“ in §3.4 |
| `kap09_10.md` §10.1 | „Kürzel: Sz = Fastfood mit z², D = dicht.“ + spätere „D_z2“, „D_gelu“ | Kürzel abschaffen: „Fastfood + z²“, „dicht + z²“, „dicht + GELU“ |
| `kap09_10.md` §10.2 | „LLäMmlein-120M“ | „LLäMmlein 120M“ (Schreibweise der Autoren prüfen) |
| `kap09_10.md` §10.2 | „Der Validierungsverlust sinkt …“ | „Der Validierungsverlust (nats je Token, kleiner ist besser) sinkt …“ |
| `kap09_10.md` §10.2 | „mit dem Exponenten b = 0,081 [0,078; 0,084] statt 0,5 (K3)“ | „mit dem Exponenten b = 0,081 [0,078; 0,084]; erwartet war ein Wachstum wie die Wurzel der Lagenzahl (b = 0,5)“ |
| `kap11_fazit.md` §11.2 | „der Holevo-Wirkungsgrad“ | „der Wirkungsgrad η (Kap. 9.2)“ |
| `kap11_fazit.md` §11.4 | „und ab mittleren Größen auch Rechenzeit“ | „und bei großen Einzelschichten auf der CPU auch Rechenzeit“ |
| Abb. 7 (`erzeuge.py`), `abbildungen.md` §3 | „16 Seeds“ (Achse Abb. 7b; Hinweis Abb. 7b) | „8 Seeds“ (JSON I-045-v5: 2840–2847) |
| Abb. 1 (`erzeuge.py`) | „gleichwertig (TOST ±0,5 pp), Wirkung klassisch erklärbar (I-038)“ | „gleich gut (Unterschied < 0,5 Prozentpunkte), Wirkung klassisch“ |
| `quellen.md` | Gottesman „(1998)“ mit Proceedings 1999 | einheitlich „Gottesman 1998 (Preprint)“, in `kap02` gleich |
| `quellen.md` | Eintrag „Huang u. a. (2021): [PLATZHALTER …]“ | vollständige Angabe (Huang, Broughton, Mohseni u. a. 2021, „Power of data in quantum machine learning“, Nature Communications 12, 2631) nach Prüfung am Original |
| `quellen.md` | fehlt | Rahimi, A.; Recht, B. (2007): Random Features for Large-Scale Kernel Machines. NIPS 20 (am Original prüfen) |
| `quellen.md` Unterstützungsleistungen | „Für den GPU-Lauf I-043-1B … nutzte ich Rechenzeit auf dem Cluster Raven“ | „Ab Oktober 2026 liefen die längeren Läufe (…) und der GPU-Lauf I-043-1B auf dem Cluster Raven“ |
