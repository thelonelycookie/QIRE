# Rückschau über alle Läufe (Stand 08.12.2026)

*Quellen: KERNAUSSAGE_2026-11-15, befunde.md (Stand 14.11., Agenda 02.12.), LABORBUCH (ERGEBNIS-Abschnitte), FEHLERBUCH, agenda.json, KREATIVITAET, SYNTHESE Welle 27.10., HANDOFF_AKTUELL (Projekt A), konv_kandidaten. Keine Zahl neu gerechnet. Nicht im Repo: Ergebnis von I-053 (offen, Raven), Projekttagebuch-Rohzahlen von T-006 außer den in befunde.md genannten. Wirkung überall klassisch (I-038): „quanten-inspirierter Vorteil“.*

## 1. Landkarte

**Clifford/Magie** (C-*, I-001…I-036-v3, I-015…I-035, T-ternaer)
- Belegt: Gelernte Zelle ≡ feste Haar-/Fastfood-Mischung (I-038 H-A/B/C, TOST ±0,5 pp). Ein Training im Clifford-Gerüst genügt (I-004-mnist R-1/R-2). Diskrete Suche ≈ volles Training auf MNIST (I-005-v2 V-1 −0,14 pp), auf Fashion −1,31 pp (V-2). T-Ersparnis 2,25 % auf MNIST (I-034).
- Widerlegt/zurückgenommen: Quantenvorteil (I-038); „Clifford = Walsh“ global (I-036 W-3, −2,03 pp); Magie hilft bei wenig Daten mehr (I-024 D-1, I-004-mnist R-3, Gegenrichtung); C-skala v1 und C-clifford v1 (Artefakte, durch v2 ersetzt); Clifford-Suche > Haar² (I-038 H-F); cliff0 gegen ternär (T-ternaer T-1 H0, −4,37 pp); ternäre Butterfly (Trainingsversagen, B-1/B-2 H0).
- Offen/nicht replizierbar: Kombi-Ersparnis auf Fashion (I-034-fashion 12,44 %, H0); Magie-Skalierung (C-skala-v2 HU); Schwierigkeit → Magiebedarf (I-035 HU); V-fashion `wartet`; T-ternaer-mehr am 02.12. verworfen.

**Auslese/Schüsse** (I-008, I-040/-v2, I-046/-v2)
- Belegt: Identität nutzt Information pro Schuss am besten, Haar +3,5 pp exakt aber −0,20 Bit (I-040-v2 H1/H4); mit 32.640 Parametern ist der Zielkonflikt lösbar (I-046 H1).
- Widerlegt: η = I/χ prognostisch (I-040-v2 H3); Lösung bei 384 Parametern (I-046-v2 H1–H3 H0); „Parität schlägt Born“ (I-008 A-2).
- Offen: Neuheit nicht per Volltext geprüft; I-008 nur beschreibend.

**Struktur/Fastfood-Bild** (I-039/-v2, I-041, I-042/-r, I-044…-v4, I-053)
- Belegt: 110 Parameter → 80,46 % MNIST (I-039 H1); Struktur ersetzt 16,8-Mio-Schicht auf Fashion (I-042-r, +0,23/+0,26 pp) und ist ab N ≥ 4096 3,6–54× schneller (nur CPU); Strukturkopf im CNN +0,96 pp gegen linearen Kopf bei 48 Epochen (I-044-v4 H1), +0,59 gegen Kklein (H2).
- Widerlegt: Born-Quadrat als bessere Nichtlinearität (I-038 H-G +0,35/0,00 pp; I-039-v2; I-041 H3; I-042 H2); Struktur auf CIFAR-Rohpixeln (−6,33 pp, I-042-r; −5,63 pp mit 3 Schichten, I-044 H1); I-044-v3-Fazit (durch v4 als Raten-/Überanpassungsartefakt zurückgenommen).
- Offen: Replikation des Strukturkopfs (I-053: CIFAR-100, SVHN, 96 Epochen, seit 02.12. auf Raven, ca. 160–170 Kernstunden, kein Ergebnis im Repo); alle Arme in I-044-v4 wählen 48 Epochen (Gitterrand).

**Struktur im Sprachmodell** (I-045…-v5, I-047, I-049, I-043-1B)
- Belegt: Bei ideal gleichen Operationen schlägt Fastfood+z² (Sz) die dichte FFN, +0,078/+0,108 bpc (I-045-v5 H1a/b), mit 4,4× weniger Parametern; z² schlägt GELU im Tensornetz (I-047 H3 +0,040 bpc); innerhalb Adapter-Familie trägt z² klein (I-043-1B H2 +0,0025 nats).
- Widerlegt: „Sz schlägt dicht“ (Frühregime, I-045-v3 H1a/b H0); Vorteil bei gleichen Matmul-FLOPs (I-045-v4 H1/H2 H0); TT-FFN (I-047 H1/H2 H0); Hourglass+LRU (I-049 H1 H0, Rauchtest-Vorteil war Frühregime); v4-Nebenbefund „schmal schlägt breit“ (Lernratenartefakt, I-045-v5 H2); Fastfood-Adapter ≥ LoRA gleicher Parameter (I-043-1B H1 H0, −0,0022 nats).
- Offen: Zeit (Torch-FWHT bei Batch 1 6,7–8× langsamer, I-045-v5); nur Byte-LM, UD_German-GSD; I-045-v3: bei d=256 verliert Sz mit mehr Training, bei d=512 holt es auf (Nachtrag 28.10.).

**Kompression/Bytes** (I-048, I-050, I-051, Welle-Rauchtests R1)
- Belegt: Rotation hilft stark bei 2 Bit (I-048; I-051 H1 0,20–0,87 bpc); Orbit-8D ≈ E8, beide gesichert über Lloyd-1D bei 2 bpw (I-050 H2).
- Widerlegt: Hadamard-Kompression schlägt kleines dichtes fp16-Modell bei gleichen Bytes (I-048 H1 Fashion/LM H0; I-051: kleineres 4-Bit-Modell gewinnt bei 2 bpw ab T = 4000); Hadamard besser als Zufalls-Orthogonale (nein, R1 und I-048).
- Offen: I-050 H1 „Orbit besser als E8“ nicht gleichwertig nachgewiesen, von einer Einheit getragen (n = 10); I-051 H2 nicht gesichert (p_Holm 0,094, n = 5); Vorbehalt `quant_rows(bits=2)` nur 3 Stufen (I-048).

**Adapter/Chatbot** (T-006, T-002-Linie, I-043-1B)
- Belegt: Gewinn monoton in Lagen, aber b = 0,081; Anteil am LoRA-Gewinn 55/57/62 % (T-006 K1/K3).
- Widerlegt: qire_L40 erreicht lora_r1 (K2, +0,1045 nats, 0/8 Seeds).
- Offen: `qire_L10_600` nur 1/8; Lernrate L20/L40 am untersten Gitterwert; T-002 hatte vier Fehler vor GPU-Lauf (HANDOFF §7); Verlust ≠ Chatqualität.

**Tensornetz/Verschränkung** (V-kompass, I-047, I-046-v2, Q-Serie)
- Belegt: nur Negatives: gewöhnliche SVD schlägt TT-Ordnungen (V-kompass, FEHLERBUCH 24.09.); Q-019W Butterfly ≈ feste WHT (HANDOFF, Tagebuch).
- Offen: V-fashion `wartet` (Priorität 3); Q-003-Tiefe/Verschränkung nicht belegt, Q-020 (b) im HANDOFF als bestätigt vermerkt, Klassik besser.

## 2. Wiederkehrende Muster

| Muster | Läufe | Ursache | Gegenmittel |
|---|---|---|---|
| Frühregime-Täuschung | I-045-v2 → v3/v5; I-049 (R2, 190 Schritte → T16000 H0); I-044-v2 → v3/v4; I-051 (T=2000 vs 16000) | zu wenige Schritte/Epochen; Lernrate nicht je T | Messlänge ≥ 10 Epochen, Lernrate je Zelle suchen, immer Zeitreihe T statt Einzelpunkt |
| Budget-/Zählungseffekte | I-045-v4 (Matmul-FLOPs) vs v5 (ideale Ops); I-039 → I-039-v2 (Strukturbits); I-044 → v2 | Währung nicht gleich definiert | Beide Zählungen berichten; Bit-, FLOP- und Parameterbudget vor dem Lauf festlegen |
| Gitterrand der Lernrate | C-skala (Stabilitätskante), I-035, I-003, C-referenz; T-006 L20/L40; I-044-v4 (48 Ep. Maximum); I-051 Mittelmodell 4e-3 | argmax auf wenigen Tuning-Seeds, Gitter ohne beide Richtungen | Gitter beidseitig verlängern, Stabilitätsabstand, Kriterium = schlechtester Tuning-Seed (C-skala-v2) |
| Effekt nur hinter guten Merkmalen | I-042 (Fashion ja, CIFAR roh −6 pp), I-044 (CNN-Kopf ja), I-034 (MNIST ja, Fashion nein) | Struktur braucht lokale/gelernte Merkmale | Immer zweiten Datensatz; Struktur nur hinter Merkmalsextraktor testen |
| „gleichwertig, aber kleiner“ statt „besser“ | I-038 H-A/B/C, I-039-v2, I-042-r, I-044-r, I-045-v5 (Speicher), I-048 | feste Struktur ersetzt, übertrifft nicht | Aussage ehrlich als Ressourcen-/Paretoaussage führen; „besser“ nur bei gleichem Budget mit starker Kontrolle |
| Ein Datensatz verallgemeinert | I-005 → I-005-v2, I-034 → I-034-fashion, I-042 CIFAR vs Fashion | Deutung aus einem Fall | Replikation auf zweitem Datensatz vor dem Aufschreiben (FEHLERBUCH 28.09.) |
| Arme mit ungleichem Start | C-clifford v1, C-fashion/C-referenz, I-003 | geerbter Kopf, zweite Phase nur in einem Arm | gleicher Start/Nachlauf je Arm; Referenz auf Instabilität prüfen |
| Positivkontrolle feuert nicht / Strohmann-Kontrolle | I-003, I-040 (PK-1), I-035 P-0; Q-003 (HANDOFF) | Verfahren findet bekannte Lösung nicht; Kontrolle schwächer als linear | PK mit dem Lernverfahren vorab testen, linearen Arm mitführen |
| Auflösung zu klein (HU) | I-001, I-004 (Ziffern), C-clifford-v2 | Grenze größer als Effekt | Auflösung vor dem Bau gegen Gesamteffekt rechnen |
| Gewinn schrumpft mit Kontrollstärke | I-038 H-G (+0,35 → 0), I-046-v2, I-048, I-051, Welle R3 (Phase = Quadrat), R1 (Zufalls-Orthogonale = Hadamard) | erste Kontrolle zu schwach | stärkste Kontrolle zuerst (Kreativitätsregel „billige Kontrollen“) |

## 3. Verbesserbare Läufe

| Lauf | Schwäche | Änderung | Aufwand | Gewinn |
|---|---|---|---|---|
| I-044-v4 / I-053 | alle Arme wählen 48 Epochen (Gitterrand); ein Datensatz | I-053 läuft (96 Epochen, 2 weitere Datensätze). Ergebnis abwarten; ggf. Gitter über 96 hinaus | läuft; ca. 160 Kernstunden | zentral: einziger „besser bei gleichem Budget“-Befund würde replizieren oder fallen |
| I-051 H2 | n = 5, p_Holm 0,094; Mittelmodell-Lernrate am oberen Rand | 10 Seeds, Gitter nach oben erweitern, GPTQ ohne Rotation (A6) in Toleranz bringen | ca. 1 Raven-Lauf, Stunden | klärt „kleineres Modell schlägt PTQ bei 2 bpw“: starke Negativaussage mit Zahl |
| I-050 H1 | von einer Einheit getragen (s3004/T4000); A hat 0,5 % mehr Bytes; Kleinmodell | n ≥ 15 Seeds, Bytes exakt gleich, E8P statt Nachbau, zweites Modell | Raven-Lauf | entscheidet, ob Orbit-8D überhaupt ≠ E8 |
| I-048 | `quant_rows(bits=2)` nur 3 Stufen, NK-Zeile unter Zufallsrate; MLP/LM klein | Quantisierer auf 4 Stufen korrigieren, I-048 wiederholen | Stunden Container/Raven | entfernt bekannten Bias gegen Quantisierungsarme |
| I-043-1B | Effekte ≈ 0,002 nats; 1 Tuning-Seed, Rate bei ¼ der Schritte; 68× mehr Adapter-FLOPs; Wikipedia teils im Vortraining | LoRA höherer Rang mit gleichen FLOPs als Kontrolle, Rate bei voller Länge, Seeds ≥ 10, anderer Korpus | 12,6 GPU-h je Lauf | sauberer Befund zu Sprachmodell-Adaptern |
| T-006 | Rate am Gitterrand; qire_L10_600 1/8; ein Modell | Rate-Gitter nach unten erweitern, L10_600 vollenden (7 Seeds) | Maltes PC, Stunden | trennt Budget- von Strukturgrenze |
| I-045-v3/v5 | nur Byte-LM, d ≤ 512, ein Korpus; Zeit nicht gemessen mit Kernel | Dimension 1024, zweiter Korpus, echter FWHT-Kernel (Zeit) | Raven, ca. 15 h je Lauf | trägt die Speicher-/Ops-Aussage; Zeitaussage erst mit Kernel |
| I-042/-r, I-044-r | 5 Epochen, keine Augmentierung, Tuning 1 Seed | Fashion mit mehr Epochen und Ratensuche je Epoche (wie I-044-v4) | Raven/Container | prüft, ob der Fashion-Gleichstand mit Vollzeit hält |
| I-041 | 32×32 nur resampelt, Zeit nur 1 Thread | echte 32×32-Daten (Fashion ist 28×28), mehrere Threads | klein | Zeitaussage tragfähig |
| I-049 | nur T = 2000 und 16000, ein Modell | Hourglass bei d = 512, mit Pooling ohne LRU getrennt | mittel | schließt oder bestätigt Frühregime-Deutung |
| I-046 / I-046-v2 | U_ff/U_givens nur 384 Parameter, MNIST | Zwischenbudgets (2k–8k), Fashion | klein | Pareto-Kurve statt zwei Punkte |
| I-034-fashion | Top-m und Stufen MNIST-kalibriert | je Datensatz kalibrieren (Hinweis im FEHLERBUCH: zwei_0_8_m48 6,5 %) | klein | Ressourcenaussage T-Gatter datensatzübergreifend |
| Magie-Linie allgemein | Kennzahlen am Gradienten gemessen (FEHLERBUCH 28.09.), viele n = 3–10 | nur falls Kapitel 11 gestärkt werden soll; sonst bewusst einfrieren | hoch | gering für „besser bei gleichem Budget“ |
| Agenda/Doku | Notizen veraltet (befunde.md §7); KERNAUSSAGE kennt I-050/I-051/I-043-1B noch als offen | nachziehen | klein | verhindert Widersprüche in der Arbeit |

## 4. Bausteine und nächster Schritt

- **Strukturkopf (Ks, Fastfood-Kopf im CNN):** I-053 auswerten; bei REPLIZIERT Kopfparameter-Pareto (49.162 vs 4.239.370) als Hauptabbildung; bei Nichtreplikation Aussage auf CIFAR-10/Fashion begrenzen (I-044-v4, I-042-r).
- **Hadamard-2-Bit / Rotation:** Rotation ist robust, Hadamard nur billiger als Zufalls-Orthogonale (I-048, R1). Nächster Schritt: gleiche-Bytes-Vergleich gegen kleines Modell mit starken Kontrollen (Welle-Kandidaten E1 Gruppenskalen, E2 Trainings-FLOP-Gleichheit, E5 Breitenskalierung; Vorab-P 40–50 %, nur Planung, nichts gerechnet). Kleines Modell gewinnt bei 2 bpw nach langem Training (I-051), also Rotation als Nachtrainingsverfahren für große fertige Modelle positionieren.
- **Fastfood+z² im LM (Sz):** Speicher-/Ops-Aussage (I-045-v5) mit echtem Kernel (Zeit) und größerem d absichern; Alternative Df_gelu/Dk bei gleichen FLOPs ist besser (I-045-v4), daher „Sz“ nur als Parameter-/Speicherbaustein.
- **z² als Aktivierung im Tensornetz/Adapter:** kleiner, aber wiederholter Befund (I-047 H3 +0,040 bpc; I-043-1B H2 +0,0025 nats; I-045-v2 H3). Nächster Schritt: z² gegen GELU bei Breite d ≥ 1024 und im Strukturkopf; I-045-v3 zeigt Breitenabhängigkeit.
- **Clifford-Suche/Orbit-Codebuch:** Suche gleich gut wie Gradient auf MNIST (I-005-v2), I-050 nur 8D-Packung. Nächster Schritt: Codebuch-Linie nur mit Replikation (n ≥ 15, E8P) weiterführen; Suche-gegen-Gradient auf Fashion nicht weiter (V-2 −1,31 pp).
- **Adapter (QIRE/Kronecker/Butterfly):** unterhalb LoRA (T-006 K2, I-043-1B H1). Nächster Schritt: nur als Speicher-Pareto (Parameter je Gewinn) argumentieren; Rate-Gitter T-006 korrigieren; L10_600 vollenden.
- **Schussbasierte Auslese (I-040/I-046):** theoretisch sauber, für das KI-Ziel randständig; als Kapitel „Mischung kostet Information pro Schuss“ einfrieren, höchstens I-046-v2 mit mittlerem Budget.
- **Byte-/Kompressionslinie (I-048/I-050/I-051):** Rate-Güte-Reihe zu Ende führen (H2 mit n = 10), Ergebnis „kleineres Modell vs PTQ“ ist als ehrliche Negativaussage publizierbar.

## 5. Methodik-Lehren

**Gut gelaufen**
- Vorregistrierung, NK/PK, TOST und Holm; Rauchtests nur auf Tuning-Seeds; Vortest `analyse()` fand 9 Fehler vor dem Lauf (A/CLAUDE.md §5).
- Zurücknahmen sind dokumentiert (C-skala v1, C-clifford v1, I-044-v3, I-045-v2-Hinweis, I-039-Vorsprung als Born); dadurch glaubwürdige Negativbefunde.
- Billige Kontrollen entlarvten schnell: R3 (Phase = Quadrat), R1 (Zufalls-Orthogonale = Hadamard), I-039-v2 (Struktur statt Born).
- Zählungen nachgerechnet (w9/w12: FLOP-Zählung Faktor 9–12, 10 Epochen) – wertvollste Funde kamen aus eigenen Ungereimtheiten (KREATIVITAET §1).
- Wiederaufnahme je Seed (Lehre aus I-036-Abbruch, Q-011 dreimal).

**Zeit gekostet**
- Q-011 dreimal abgebrochen ohne Wiederaufnahme; I-036 Container-Neustart (FEHLERBUCH 05.10.).
- Gleiche Fehlerklasse „Rate an Stabilitätskante“ dreimal in einer Nacht (I-035) trotz Regel.
- Eine Kette aus Folgeläufen nach Frühregime (I-045 → v2 → v3 → v4 → v5; I-044 bis v4): insgesamt acht Läufe, um einen Effekt zu klären, der in v1 als Hinweis stand.
- Läufe uncommittet/ohne Laborbuch (I-004-mnist, drei Tage); Agenda-Notizen und Auswertungsvorzeichen (I-045-v3 H2) falsch gedeutet.
- Viele FEHLERBUCH-Einträge noch ohne „Lehre“ (I-038, I-040, I-041, I-042, I-044, I-045, I-048, I-043-1B: „vom Menschen nachzutragen“).

**Vorschläge**
1. Standardprofil für jeden Effizienzlauf: Zeitreihe in T (mind. 3 Punkte), Lernrate je Zelle, beidseitige Gitterverlängerung, Rate-am-Rand-Warnung im Urteil automatisch (Lehre I-035 sinngemäß).
2. Zählungen als Pflichtfeld der Vorregistrierung: Parameter, Bytes (inkl. Skalen), ideale Ops, Matmul-FLOPs, Zeit.
3. Zweiter Datensatz in der Vorregistrierung als Teil der Familie, nicht als spätere Replikation (I-005, I-034, I-042).
4. Stärkste Kontrolle zuerst (linearer Arm, Zufalls-Orthogonale, kleines dichtes Modell gleicher Bytes), vor Aufbau teurer Läufe als Rauchtest.
5. Vorab-Tipps mit Wahrscheinlichkeit festhalten und Brier-Wert führen (KREATIVITAET §4); `ideen.json` nutzen.
6. FEHLERBUCH-Lehren am Lauftag eintragen; Laborbuch + Commit im selben Zug.
7. Vorzeichenkonvention (Differenz „A − B“ mit „positiv = besser“) ins Urteil schreiben (I-045-v3, I-045 H2).

## 6. Fünf aussichtsreichste Ansatzpunkte für „besser bei gleichem Budget“ bis 03.01.2027

Randbedingung: neue vorregistrierte Läufe nur mit Maltes Freigabe; Raven-Läufe brauchen Tage. Keine Erfolgswahrscheinlichkeiten über die Vorab-Tipps der Quellen hinaus angegeben.

1. **I-053 abwarten und gezielt absichern (Strukturkopf).** Einziger positiver Befund bei vollem Training gegen faire Köpfe (I-044-v4 H1/H2, +0,96/+0,59 pp, n = 10, Ks 82,30 %). Läuft bereits; Auswertung entscheidet, ob der Hauptsatz der Arbeit steht. Zusätzlich: Ks gegen Kklein bei exakt gleichen Kopf-FLOPs.
2. **Kleines Modell + Rotation + Nachtraining (E2/E3, gleiche Bytes und Trainings-FLOPs).** I-051 zeigt, dass das kleinere 4-Bit-Modell bei 2 bpw gewinnt; die offene Frage „Rotation in QAT“ (E3) und Trainings-FLOP-Gleichheit (E2) kann zu „besser bei gleichen Bytes“ führen, wenn das Training mit Rotation das 4-Bit-Mittelmodell schlägt. Aufwand klein (Container, ca. 8 min je Rauchtest), danach Raven-Lauf. Risiko: I-048 und I-051 sprechen bisher dagegen.
3. **Sz bei idealer Operationszahl mit echtem Kernel (I-045-v5 Verlängerung).** Gewinn +0,078/+0,108 bpc bei 4,4× weniger Parametern ist der stärkste LM-Befund; fehlt: Zeitmessung mit CUDA/C-FWHT und zweiter Korpus. Chance, aus „kompakter“ ein „schneller und kleiner“ zu machen; reines Messprojekt ohne neue Idee.
4. **z²-Aktivierung als billiger, wiederholter Mikrogewinn (I-047 H3, I-043-1B H2, I-045-v2 H3).** Bei gleichen FLOPs/Parametern, in verschiedenen Strukturen, stets positiv aber klein (0,0025–0,04). Vorschlag: eine einzige Familie mit z² gegen GELU in dichter FFN bei d ≥ 1024, T-Reihe und Lernrate je Arm; Ergebnis ist ehrlich „kleiner Vorteil, klassische Erklärung“.
5. **Welle-Kandidaten mit gleichen FLOPs und Bytes und billigem Test:** K18 (2-Bit-Zwilling/Bandbreitenmessung, Vorab-P 55 %), E12 (1-Bit-Netz mit Skalennachtraining, P 50 %, Jury 5), E4 (Block-Hadamard, P 55 %), E10 (Entropiecodierung nach Rotation, P 60 %, Jury 2,5), K11 (Fliegen-Hash-Kopf, P 40 %, Jury 4). Alle Rauchtests ohne Freigabe auf Tuning-Seeds; Auswahl nach dem Prinzip „stärkste Kontrolle zuerst“. Die Vorab-P stammen aus der Konvergenz vom 28.10., nicht validiert.

Nicht empfohlen: Magie-Linie, Tensor-Train, Hourglass/LRU ohne neue Idee, Adapter gegen LoRA ohne neue Hebel (jeweils H0 mit Zahl, siehe §1).
