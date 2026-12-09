# Befundtabelle QIRE (Grundlage der schriftlichen Arbeit)

*Stand 14.11.2026 (Statuszeilen zu I-050, I-051, I-043-1B, I-053 am 09.12.2026 nachgezogen). Erstellt aus `INSTITUT/agenda.json` (Status erledigt), `INSTITUT/ergebnisse/*.json`, `INSTITUT/LABORBUCH.md`, `UEBERARBEITUNG_2026-09-23/A/` (T-006), `INSTITUT/phase2/*`. **Keine Zahl ist neu gerechnet**: Jede Zahl steht wörtlich in der genannten Quelle. Urteilswörter sind die Rohlabels aus dem Ergebnis-JSON (`urteil`) bzw. dem Laborbuch.*
*Leitlinie: ehrlich „quanten-inspiriert“. Die Wirkung der QIRE-Zelle ist klassisch erklärbar (I-038). Kein Quantenvorteil.*

**Quellenkürzel.** `E/` = `INSTITUT/ergebnisse/`. `LB` = `INSTITUT/LABORBUCH.md` (Abschnitt = Datum und Titel der Überschrift). `PT` = `UEBERARBEITUNG_2026-09-23/A/PROJEKTTAGEBUCH.md`. JSON-Schlüssel stehen als `urteil["…"]`. Kapitel = `JUGEND_FORSCHT/GLIEDERUNG.md` §4 (Kap. 5–10; die Magie-/Clifford-Linie läuft nach GLIEDERUNG als Absatz in Kap. 11).
**Wichtig:** `KERNAUSSAGE_2026-10-07.md` und `GLIEDERUNG.md` (14.10.) kennen die Läufe ab 22.10. noch nicht (I-045-v3/v4/v5, I-044-v4, I-046-v2, I-047, I-048, I-049, T-ternaer-butterfly). Sie ändern die Aussagen zu Sprachmodell, CNN-Kopf und Zielkonflikt (siehe §6 und §7).

---

## 1. Zählung

- Agenda (Stand 02.12.2026): 66 Punkte, davon **59 erledigt** (darunter I-043-1B, I-050, I-051), 4 idee, 1 wartet, 2 verworfen_papier.
- Zusätzlich in `E/`, aber nicht in der Agenda als eigene ID: `C-kodierung`, `C-diagnose-kopf` (explorativ), drei Rauchtests (`I-038-schnell`, `I-041-schnell`, `I-045-schnell`, **keine Befunde**; NK/PK durchgefallen bzw. „zu wenige gepaarte Seeds“).
- `I-004-mnist` hat zwei Ergebnis-JSONs (`…_172251`, `…_230020`) mit identischen Urteilen und Seeds (LB 25.09.2026 17:22: „zweiter Start, keine zweite Stichprobe“).
- Projekt A: T-006 (Kern fertig, Auswertung im Projekttagebuch, optionaler Arm 1/8).

---

## 2. Schnellübersicht (ID, Kapitel, Hauptlabel)

| ID | Kap. | Hauptlabel (Rohlabel) |
|---|---|---|
| I-038 | 5, 6 | H-A/B/C GLEICHWERTIG; H-D HAAR_BESSER; H-E QUADRAT_TRAEGT; H-G BORN_BESSER (MNIST) / GLEICHWERTIG (Fashion) |
| I-005-v2 | 5, 11 | V-1 GLEICHWERTIG (MNIST); V-2 VOLL_BESSER (Fashion) |
| I-039 | 7 | H1 BESTAETIGT; H2 UEBERLEGEN; H3 MISCHUNG_TRAEGT |
| I-039-v2 | 6, 7 | H1/H2 GLEICHWERTIG (b_ff vs k3_abs) |
| I-041 | 6, 7 | H1 HAAR_BESSER; H2 VORSPRUNG_WAECHST (MNIST); H3 HU/H0; H4 GLEICHWERTIG |
| I-042 / I-042-r | 7, 8 | CIFAR H1 H0; Fashion H1 NICHT_UNTERLEGEN; H3 E_DOMINIERT |
| I-044 / -r / -v2 / -v3 / -v4 | 8 | H1 H0 (MLP); CNN-Kopf NICHT_UNTERLEGEN; v3 H0; v4 STRUKTUR_HAELT |
| I-040 / I-040-v2 | 9 | H1 IDENTITAET_BESTE; H4 ZIELKONFLIKT; H3 H0 |
| I-046 / I-046-v2 | 9 | H1 ZIELKONFLIKT_TRAINIERBAR; v2: H1/H2/H3 H0 |
| I-045 / v2 / v3 / v4 / v5 | 6, 10 | I-045 H1–H3 H0; v2 SZ_BESSER; v3 H1a/b H0; v4 H1/H2 H0; v5 H1a/b SZ_BESSER |
| I-047 | 6, 10 | H1/H2 H0; H3 QUADRAT_TRAEGT |
| I-048 | 7 | H1 HU/H0/H0; H2 AEQUIVALENT; H3 HU/H0 |
| I-049 | 10 | H1 H0; H2 SCHRUMPFT |
| T-ternaer / T-ternaer-butterfly | 7 | T-1/T-2 H0; B-1/B-2 H0 (Trainingsversagen) |
| T-006 (Projekt A) | 10 | K1 STRENG_MONOTON; K2 LORA_BESSER; K3 SAETTIGT_UNTER_WURZEL |
| Magie-/Clifford-Linie (C-*, I-001…I-036-v3, I-008, I-015…I-035) | 11 | siehe §3.7 |
| I-050 | 7.5 | Orbit-8D ≈ E8 (A−B −0,0195 bpc, nicht gleichwertig nachgewiesen); Gewinn aus 8D-Packung |
| I-051 | 7.5 | H1 abgelehnt (Rotation hilft bei 2 bpw, 0,20–0,87 bpc); kleineres 4-Bit-Modell gewinnt bei langem Training; H2 nicht gesichert; H3 NEIN |
| I-043-1B | 10.3 | H1 H0 (LoRA r=4 besser um 0,0022 nats); H2 BORN_TRAEGT (+0,0025 nats) |

---

## 3. Befunde je Lauf

### 3.1 Kap. 5 und 6: QIRE-Zelle, feste Mischung, Born-Quadrat

#### I-038 „Struktur-Äquivalenz“ (Kap. 5 und 6, Pflichtbefund)
- **Frage:** Ist die gelernte QIRE-Zelle gleichwertig zu klassischer dichter Mischung plus Quadrat, und was trägt das Born-Quadrat?
- **Aufbau:** MNIST und Fashion-MNIST 16×16 (8 Qubits), 20 Seeds 2000–2019 (Suche nur gepaart auf 2000–2009), Tuning-Seed 2099; 15 Arme (`pix_softmax`, `ident_sq`, `haar_sq`, `haar_lin`, `fastfood2`, `qire_zufall`, `qire`, `qire_nocnot`, `suche`, `cayley`, `haar_relu/tanh/abs`, `haar_sq_ohnenorm`, `mlp9`); TOST ±0,5 pp, Holm ×7; NK Zufallslabel, PK (H-D und H-E).
- **Hypothesen und Urteil:** NK BESTANDEN; PK beide BESTANDEN. H-A GLEICHWERTIG (beide Datensätze), H-B GLEICHWERTIG, H-C GLEICHWERTIG, H-D HAAR_BESSER, H-E QUADRAT_TRAEGT, H-F HU (MNIST) / SUCHE_NICHT_BESSER (Fashion), H-G BORN_BESSER (MNIST) / GLEICHWERTIG (Fashion).
- **Zahlen** (Quelle `E/I-038__20261006_065007.json`, `urteil[…]`):
  - H-A: +0,18 pp (MNIST, `urteil["H-A-MNIST"]`), +0,10 pp (Fashion, `urteil["H-A-Fashion"]`); H-B +0,22 / +0,07 pp; H-C +0,09 / +0,01 pp.
  - H-D: +2,84 pp (MNIST), +1,43 pp (Fashion). H-E: +2,21 / +1,27 pp.
  - H-G: MNIST +0,35 pp [+0,27; +0,43] (Gegner `haar_abs`), Fashion +0,00 pp [−0,11; +0,12].
  - H-F: MNIST −0,04 pp (HU), Fashion −1,11 pp (SUCHE_NICHT_BESSER); `urteil["B-MNIST"]`: Cayley − QIRE +1,61 pp bei 35210 vs 2602 Parametern.
- **Einschränkungen:** Suche nur 10 gepaarte Seeds; Bilder 16×16; H-G klein und nicht auf Fashion übertragbar; spätere Läufe (I-039-v2, I-041 H3, I-042 H2) bestätigen keinen allgemeinen Born-Vorteil.
- **Quelle Text:** LB „06.10.2026 – I-038 ERGEBNIS“.

#### I-039-v2 „fairer Bit-Vergleich“ (Kap. 6, 7)
- **Frage:** Bleibt der Vorsprung von b_ff (110 reelle Parameter + 882 Strukturbit) gegen klassische Arme mit gleichem Bitbudget?
- **Aufbau:** MNIST 16×16, 20 Seeds 2100–2119, Arme k1_lin, k1_quad, k1_fisher, k2_relu, k2_abs, k3_relu, k3_abs, d; PK-1/PK-2/NK OK.
- **Urteil:** H1 GLEICHWERTIG, H2 GLEICHWERTIG (beide `urteil["H1"]`, `urteil["H2"]`).
- **Zahlen** (`E/I-039-v2__20261006_100331.json`): b_ff − k3_abs = −0,39 pp (80,26 vs 80,65 %; TOST ±1 pp); `urteil["Z"]`: k2_relu 79,8, k1_lin 79,4, d 75,0.
- **Einschränkungen:** ein Datensatz; Vorsprung stammt aus Mischung + Gruppierung, nicht aus dem Quadrat.

#### I-041 „Skalierung 16×16 → 32×32“ (Kap. 6 und 7)
- **Frage:** Bleibt der Vorsprung Haar² − Pixel-Softmax bei 32×32, und wächst der Born-Vorsprung gegen |z|?
- **Aufbau:** MNIST, Fashion (16 und 32), 10 Seeds 2060–2069, Tuning 2097; NK BESTANDEN, PK BESTANDEN; Zeitmessung FWHT-Fastfood gegen dicht.
- **Urteil:** H1 HAAR_BESSER (beide); H2 VORSPRUNG_WAECHST (MNIST) / HU (Fashion); H3 HU (MNIST) / H0 (Fashion, schrumpft); H4 GLEICHWERTIG (beide).
- **Zahlen** (`E/I-041__20261006_100927.json`): `urteil["H1-MNIST"]` d +4,33 pp [+4,13; +4,52]; `urteil["H2-MNIST"]` +1,64 pp; `urteil["H1-Fashion"]` +1,93 pp; `urteil["H3-Fashion"]` −0,57 pp; `urteil["H4-MNIST"]` +0,07 pp; `urteil["B-Zeit"]`: schneller ab N = 1024 (Batch 1) / 2048 (Batch 64), Operationsverhältnis 89,0 bei N = 1024.
- **Einschränkungen:** 32×32 resampelt (kein neuer Bildinhalt); Zeit nur CPU, 1 Thread.

#### I-005-v2 (Kap. 5 Rand, Kap. 11) siehe §3.7.

### 3.2 Kap. 7: Effizienz

#### I-039 „MNIST mit ~100 Parametern“
- **Frage:** Erreicht eine Born-Zelle (Fastfood-Mischung, Gruppierung) ≥ 70 % MNIST mit ≤ 110 reellen Parametern?
- **Aufbau:** MNIST 16×16, 20 Seeds 2020–2039, Tuning-Seeds 2090–2092; Arme a–f (b_ff u. a.); PK-1/2, NK OK. Offenlegung: Rauchtest einmal auf Mess-Seed 2020 (150 Schritte), Kriterien vorher fixiert.
- **Urteil:** H1 BESTAETIGT, H2 UEBERLEGEN, H3 MISCHUNG_TRAEGT.
- **Zahlen** (`E/I-039__20261006_051108.json`, `urteil["H1"]`, `["H2"]`, `["H3"]`): 80,46 ± 0,81 % bei 110 reellen Parametern (882 Bit formal / 3046 streng); b_ff − klassisch (d, 74,84 %) = +5,61 pp; b_ff − (c) = +2,74 pp.
- **Einschränkungen:** H2 unfair bezüglich Strukturbits; durch I-039-v2 relativiert (Vorsprung = Struktur, nicht Born).

#### I-042 und I-042-r „Strukturschicht in groß“
- **Frage:** Ersetzt eine feste/diagonal trainierte Fastfood-Schicht die dichte erste MLP-Schicht bei N bis 16.384?
- **Aufbau:** CIFAR-10 und Fashion-MNIST 32×32, Arme A dicht, B Fastfood-2 fest + z², C … + |z|, D … + ReLU, E trainierte Diagonalen + z², K niedriger Rang; N bis 16384; 5 Epochen. I-042: 5 Seeds 2200–2204 (Profil „gekuerzt“); I-042-r: 15 neue Seeds 2210–2224. NK BESTANDEN.
- **Urteil I-042-r:** CIFAR H1 H0; Fashion H1 NICHT_UNTERLEGEN; Fashion H3 E_DOMINIERT. **I-042 (zusätzlich):** H2B-C CIFAR BORN_BESSER, H2B-D CIFAR KLASSISCH_BESSER, H2B-C Fashion KLASSISCH_BESSER, H2B-D Fashion BORN_BESSER, H3-CIFAR E_DOMINIERT, H4 B_SCHNELLER (beide Datensätze).
- **Zahlen:** `E/I-042-r__20261007_095606.json`: `urteil["H1-CIFAR"]` H1B −6,33 pp, H1E −6,30 pp; `urteil["B-CIFAR"]` A 55,31 / B 48,97 / E 49,00 %; `urteil["H1-Fashion"]` +0,23 / +0,26 pp (Parameter A 16.793.600); `urteil["B-Fashion"]` A 88,93, B 89,16, E 89,18 %; `urteil["H3-Fashion"]` +22,84 pp. `E/I-042__20261006_133726.json`: `urteil["H2B-C-CIFAR"]` +0,34 pp, `["H2B-D-CIFAR"]` −3,18 pp, `["H2B-C-Fashion"]` −0,36 pp, `["H2B-D-Fashion"]` +0,57 pp, `["H4-CIFAR"]` Verhältnis A/B bei N ≥ 4096 min 7,43 max 54,40, `["H4-Fashion"]` min 3,58 max 19,39.
- **Einschränkungen:** nur CPU-Zeit; keine Augmentierung; 5 Epochen; Tuning nur auf 1 Seed; n = 5 (I-042) bzw. 15 (I-042-r).

#### I-048 „Kompression bei gleichen Bytes“ (Raven)
- **Frage:** Schlägt Hadamard-Rotation + Clip bei 2/3 Bit ein kleines dichtes fp16-Modell bei gleichen Bytes?
- **Aufbau:** MNIST und Fashion (MLP 784-512-512-10), Byte-LM d = 128 (16000 Schritte); 10 Seeds 2800–2809 (NK 2810/2811), Tuning 2890; Arme fp, had, orth, roh, klein, nr, svd_entropie, svd_gleich.
- **Urteil** (`E/I-048__20261028_123048.json`): NK BESTANDEN (alle drei); H1 HU (MNIST), H0 (Fashion), H0 (LM); H2 AEQUIVALENT (MNIST b3 und b2, LM b3), sonst HU; H3 HU, nur LM b2 H0.
- **Zahlen:** `urteil["H1|mnist"]` +0,146 pp; `urteil["H1|fashion"]` −2,758 pp; `urteil["H1|lm"]` −1,686 bpc; `urteil["B"]`: Fashion had|b2 86,495, klein|b2 89,253; LM klein|b3 2,226.
- **Einschränkungen:** `quant_rows(bits=2)` nutzt nur 3 Stufen (LB 28.10.: „Vorbehalt Nachtrag“), also konservativ gegen die Quantisierungsarme; deckt sich mit QuaRot/QuIP-Literatur, kein eigener Vorteil.

#### T-ternaer (Kap. 7)
- **Frage:** Ist die Clifford-gerundete Zelle (cliff0, multiplikationsfrei) bei sehr kleinem Speicher konkurrenzfähig zur ternären 256×256-Schicht?
- **Aufbau:** MNIST 16×16 (8 Qubits), 10 Seeds 310–319, Arme voll, cliff0/2/4, ternaer(_quad), ternaer8(_quad), dicht_quad, identitaet.
- **Urteil** (`E/T-ternaer__20261007_112248.json`): V-1 H1, V-2 H1; T-1 H0, T-2 H0; T-3 beschreibend.
- **Zahlen:** `urteil["T-1"]` cliff0 − ternaer_quad = −0,0437 (KI [−0,0470; −0,0405]); `["T-2"]` cliff4 − ternaer_quad = −0,0259; `["T-3"]` ternaer_quad − dicht_quad +0,0007, cliff0 − ternaer8_quad +0,0648, ternaer_quad − ternaer +0,0621. LB 07.10. „T-ternaer ausgewertet“: cliff0 (64 Bit) +6,5 pp gegen ternaer8_quad (3.278 Bit); Ternärisierung kostet +0,07 pp.
- **Einschränkungen:** Pareto-Lage, kein Sieg; Wiederholung T-ternaer-mehr offen (agenda: `wartet`, Modul nicht gebaut).

#### T-ternaer-butterfly (Raven)
- **Frage:** Liegt die Lücke cliff0/voll gegen ternaer_quad an der Clifford-Geometrie oder an der Parameterzahl?
- **Aufbau:** MNIST, Butterfly-Struktur (8 Qubits × 4 Lagen, 32 2×2-Blöcke) mit ternären Einträgen; 10 Seeds 2660–2669; Arme u. a. bfly_tern_quad, bfly_real_quad.
- **Urteil** (`E/T-ternaer-butterfly__20261027_142656.json`): V-1 H1, V-2 H1; B-1 H0, B-2 H0.
- **Zahlen:** `urteil["B-1"]` bfly_tern_quad − cliff0 = −0.5854; `["B-3"]` bfly_real_quad − voll = −0.0063. LB 28.10.: bfly_tern_quad 33,06 %, unter identitaet (89,65 %); bfly_real_quad 93,40 %.
- **Einschränkungen:** Kein Geometriebefund, sondern Optimierungsversagen des ternären Arms (LB 28.10.); Frage bleibt für den ternären Arm offen.

#### I-050 „Clifford-Orbit-Codebuch gegen E8 bei gleichen Bytes“ (Kap. 7.5, Raven)
- **Frage:** Schlägt ein Codebuch aus der Clifford-Orbit-Struktur (8D) einen E8-Nachbau bei gleichen Bytes?
- **Aufbau:** Byte-LM, Seeds 3000–3004 × T 4000/8000 (10 Einheiten), Arme A Hadamard + Orbit-8D (3 bpw: Orbit-4D), B Hadamard + E8-Nachbau, C Hadamard + Lloyd-1D, D Lloyd-1D, E g16 + 8-Bit-Skalen; Raven Job 31842111; LABORBUCH 03.11.2026 „I-050 ERGEBNIS“.
- **Urteil** (`ergebnisse/I-050/auswertung.json`): H1 (TOST A−B, ±0,02): Gleichwertigkeit nicht nachgewiesen, „Orbit besser als E8“; H2 (2 bpw, Holm über 6): A und B gesichert besser als C, D, E (10/10).
- **Zahlen:** `mittel` 2 bpw A 2,603 ± 0,055 (2,109 bpw), B 2,623 ± 0,077 (2,098), C 2,753, D 2,884, E 3,256; 3 bpw A 2,389, B 2,388. `H1`: diff_mittel −0,0195 bpc, 90-%-KI [−0,0377; −0,0013], p_TOST 0,48, p_zweiseitig 0,08, n 10. H3 (C−D) −0,131 bpc [−0,180; −0,082] (2 bpw).
- **Einschränkungen:** Unterschied zweiseitig nicht signifikant, stark von einer Einheit getragen (s3004/T4000 −0,090); A hat 0,5 % mehr Bytes; 3 bpw Arm A = Orbit-4D; E8 ist Nachbau mit Heuristik-Kodierer, nicht E8P; langweiligste Erklärung (8D-Packung statt Quantenstruktur) vereinbar; Kleinmodell, ein Datensatz.

#### I-051 „byte-faire Rate-Güte-Messreihe“ (Kap. 7.5, Raven)
- **Frage:** Wie verhalten sich Rundungsverfahren (mit/ohne Rotation) und ein kleineres Mittelmodell bei gleichen Gesamtbytes (2/3/4 bpw) über die Trainingslänge?
- **Aufbau:** Byte-LM, Seeds 3100–3104 × T 2000/4000/8000/16000 (20 Einheiten); Raven Jobs 31848313/31848314; Tuning-Seed 950; LABORBUCH 03.11.2026 „I-051 ERGEBNIS“.
- **Urteil** (`ergebnisse/I-051/auswertung.json`): H1 ABGELEHNT (Rotationsarme bei ≈ 2 bpw gesichert besser als bester rotationsfreier Arm); H2 nicht gesichert; H3 NEIN.
- **Zahlen:** `H1` diff 0,20–0,87 bpc (p_Holm ≤ 0,005; z. B. had_e8<msb@T16000 −0,8665). Test-bpc ≈ 2 bpw, T = 16000: Had+E8 2,702, Mittelmodell 4 Bit 2,251 (`zielpunkte["z2_T16000"]`: mittel_q4 2,2515). `H2` z2: Differenz Mittel − bester PTQ +0,042 / −0,137 / −0,244 / −0,451 (T 2000…16000), 5/5 Steigungen < 0, p_Vorzeichen 0,031, p_Holm 0,094. 4 bpw ab T = 8000 GPTQ-artig mit Hadamard vorn (2,2194; 2,1160). `H3` Spearman ρ 0,84/0,94/0,90/0,76, Mittel 0,86.
- **Einschränkungen:** GPTQ ohne Rotation (A6, 2,25 bpw) außerhalb der 5-%-Toleranz, fehlt im H1-Vergleich; Lernrate des Mittelmodells am oberen Gitterrand (4e-3); MSB ohne lokale Suche; GPTQ nicht sequentiell; Orbit-8D nur als Anschluss an I-050; n = 5; ein Modell, ein Datensatz.

### 3.3 Kap. 8: Grenzen der Struktur

#### I-044 „CIFAR-10 tiefer und im CNN“
- **Frage:** Schließen mehrere Strukturschichten (MLP) oder ein Strukturkopf (CNN) die −6-pp-Lücke aus I-042?
- **Aufbau:** CIFAR-10, Teil 1 MLP N = 4096 (A, A2, S1–S3), Teil 2 CNN (Kd, Ks, Kcd, Kcs); 4 Epochen; 5 Seeds 2300–2304, Tuning 2399; NK BESTANDEN.
- **Urteil:** H1 H0; H2 H0; H3 NICHT_UNTERLEGEN; H4 HU.
- **Zahlen** (`E/I-044__20261006_155444.json`): `urteil["H1"]` −5,63 pp; `["H2"]` −1,50 pp; `["H3"]` +1,79 pp; `["B"]` A 54,04, S3 48,42, Kd 72,11, Ks 73,90; `["B-Zeit"]` Kd/Ks batch1 3.013.
- **Einschränkungen:** n = 5; 4 Epochen; Replikation I-044-r.

#### I-044-r (Replikation Teil 2)
- **Aufbau:** 15 neue Seeds 2310–2324. **Urteil** (`E/I-044-r__20261007_075727.json`): H3 NICHT_UNTERLEGEN (+1,89 pp [+1,69; +2,09]); H4 NICHT_UNTERLEGEN (−0,63 pp); `["B"]` Kd 72,44, Ks 74,33. Kopfparameter Ks 49162 gegen Kd 4239370, also ≈ 85× weniger (`E/I-044-v2__20261007_112259.json` `urteil["B"]`; LB 06.10. I-044).

#### I-044-v2 „Strukturkopf gegen faire Köpfe“
- **Aufbau:** Seeds 2330–2344, 4 Epochen; Arme Ks, Kd, Klin, Kreg, Kklein. **Urteil** (`E/I-044-v2__20261007_112259.json`): H1a/b/c NICHT_UNTERLEGEN, H2 STRUKTUR_HILFT; `["H1a"]` +0,83 pp gegen linearen Kopf, `["H1b"]` +2,72, `["H1c"]` +1,66; `["B"]` Ks 74,27, Klin 73,44, Kd 72,26. **Einschränkung:** nur 4 Epochen.

#### I-044-v3 „Epochenreihe 4/12/24“
- **Aufbau:** Seeds 2350–2357 (n = 8), Raten aus v2 übernommen. **Urteil** (`E/I-044-v3__20261007_153149.json`): H1 H0 (−0,51 pp [−0,78; −0,23]), H2 HU (−0,20 pp), H3 SCHRUMPFT (−0,87 pp). `["B"]` 24 Ep.: Ks 74,01, Klin 74,52. **Einschränkung:** Raten nicht je Epochenzahl gesucht; **durch I-044-v4 als Raten-/Überanpassungsartefakt eingestuft** (LB 28.10.).

#### I-044-v4 „Epochenreihe 4/12/24/48 mit Ratensuche und Augmentierung“ (Raven)
- **Aufbau:** CIFAR-10, Seeds 2710–2719 (n = 10), Tuning 2399, Lernratensuche je (Arm, Epochenzahl), Crop + Spiegeln; NK BESTANDEN (9,6 %).
- **Urteil** (`E/I-044-v4__20261028_132339.json`): H1 STRUKTUR_HAELT (Ks−Klin +0,96 pp [+0,71; +1,21]); H2 STRUKTUR_HAELT (Ks−Kklein +0,59 pp); H3 WAECHST (+3,20 pp von 4 zu 48 Epochen). `["B"]`: 48 Ep. Ks 82,30, Klin 81,34, Kklein 81,71; 4 Ep. Ks 70,58, Klin 72,83.
- **Einschränkungen:** alle Arme wählen 48 Epochen (Gitterrand); keine Replikation auf zweitem Datensatz (LB 28.10.). **Schlüsselbefund:** erster gesicherter positiver Strukturbefund bei vollem Training; widerspricht dem Fazit von I-044-v3.

### 3.4 Kap. 9: Messphysik, Information pro Schuss

#### I-008 „Schuss-Budget“ (Q3)
- **Aufbau:** Ziffern 8×8 (8 Seeds), MNIST 3 Seeds beschreibend (JSON-Seeds 40–52). **Urteil** (`E/I-008__20260924_183851.json`): A-1 HU („KI überdeckt die 1-pp-Grenze“), A-2 H0 („born signifikant besser“, Hypothese war „paritaet schlägt born“). **Zahlen** (LB 24.09., Abschnitt „I-008 Schuss-Budget (Q3)“): born Ziffern S = 1.000 0,959, exakt 0,967; MNIST born S = 1.000 0,924, exakt 0,938. **Einschränkung:** beschreibend; „≈ 1.000 Schüsse je Bild“ ist Deutung im LB.

#### I-040 und I-040-v2 „Holevo-Wirkungsgrad“
- **Frage:** Wie viel der Holevo-Größe nutzt eine Born-Auslese pro Schuss, und was kostet Mischung an Information pro Schuss?
- **Aufbau:** MNIST 16×16; I-040 Seeds 2050–2059, I-040-v2 Seeds 2150–2159, Tuning 2198; 5 Arme (Identität, Haar, Suche u. a.); NK OK; Schüsse S ∈ {10, 30, 100, …}.
- **I-040:** PK-1 versagt (HU PK_VERSAGT, 0,868 < 0,88), H1 IDENTITAET_BESTE (+0,197 Bit), H2/H3 HU PK_VERSAGT (`E/I-040__20261006_070724.json`, `urteil["PK-1"]`, `["H1"]`).
- **I-040-v2** (`E/I-040-v2__20261006_095500.json`): PK-1 OK; H1 IDENTITAET_BESTE (Identität − Haar +0,201 Bit, − Suche +0,195 Bit, 10/10 Seeds, Holm-p 0,0039); H2 SCHUSSBEWUSST_BESSER (+0,015/+0,012/+0,003 bei S = 10/30/100, Genauigkeitsanteil); H3 H0 ETA_NICHT_PROGNOSTISCH (ρ 0,7, p 0,9333); H4 ZIELKONFLIKT (Genauigkeit Haar−id +0,0350, Information id−Haar +0,201 Bit).
- **Einschränkungen:** Testbilder aus denselben 10.000 offiziellen Bildern; η nur 5 Arme; Literaturneuheit nicht per Volltext geprüft.

#### I-046 „Pareto-Front Genauigkeit × Information pro Schuss“
- **Frage:** Ist der Zielkonflikt fester Mischungen trainierbar aufzulösen?
- **Aufbau:** MNIST, gelernte Orthogonale U (32.640 Parameter), λ ∈ {0; 0,25; 0,5; 0,75; 0,9; 1}, 400 Adam-Schritte, Seeds 2460–2469, Tuning 2479; NK/PK BESTANDEN.
- **Urteil** (`E/I-046__20261007_155333.json`): H1 ZIELKONFLIKT_TRAINIERBAR (I +0,412 Bit, acc +1,176 pp, p_Holm 0,00293); H2a INFO_UEBER_FEST (+0,2529 Bit); H2b GENAUIGKEIT_UEBER_FEST (+2,48 pp).
- **Zahlen** `urteil["B"]`: L25 acc_inf 95,19 % / 0,568 Bit; L100 95,10 % / 0,614 Bit; haar 93,80 % / 0,161 Bit; id 90,11 % / 0,361 Bit.
- **Einschränkungen:** gelernte U hat 32.640 freie Parameter (kein fairer Budgetvergleich); Neuheit nur aus Auszügen geprüft.

#### I-046-v2 (Raven, gleiches Parameterbudget)
- **Aufbau:** Arme U_voll (32.640), U_ff (384), U_givens (384), Seeds 2640–2649, Tuning 2697. **Urteil** (`E/I-046-v2__20261027_142828.json`): NK/PK BESTANDEN; H1 H0, H2 H0, H3 H0 (alle p_Holm 1).
- **Zahlen** `urteil["H1"]`: acc +0,684 pp, I −0,1236; `["H2"]` acc −1,320 pp, I −0,1518; `["B"]`: voll100 95,32 %/0,614 Bit, ff25 94,57 %/0,236 Bit, ff100 94,06 %/0,335 Bit, id 90,27 %/0,360 Bit.
- **Aussage:** Bei 384 Parametern dominiert keine strukturierte Drehung beide festen Basen. **Dämpft I-046 H2.**

### 3.5 Kap. 6 und 10: Sprachmodell (Byte-LM, UD_German-GSD)

Gemeinsamer Aufbau: Byte-Sprachmodell (UD_German-GSD), Test-bpc (kleiner = besser), NK permutierte Bytes. Rechnen I-045 bis I-045-v2 im Container, ab v3 auf MPCDF Raven.

#### I-045 (Container)
- **Frage:** Ersetzt eine Fastfood-FFN (Sb, GELU) die dichte FFN im 4-Lagen-Modell (d = 256)?
- **Aufbau:** 5 Seeds 2400–2404, Tuning 2499, 1000 Schritte; Arme D, S, Sb, L, Sz (Sz nur Nebenarm).
- **Urteil** (`E/I-045__20261007_070706.json`): H1 H0, H2 H0, H3 H0 (alle p_Holm 1). `["H1"]` d −0,0807 bpc; `["H2"]` −0,0386; `["H3"]` −1,2232 ln-Zeitverhältnis; `["B"]` D 3,5162, Sb 3,5969, Sz 3,4100; `["B-Zeit"]` D/Sb 0,17 (Sb schlechter). Der Sz-Befund ist ausdrücklich „nicht konfirmatorisch“.

#### I-045-v2 (Container)
- **Frage:** Struktur oder Aktivierung? Arme D_gelu, D_z2, Sz, S_gelu, L_z2, D_relu2.
- **Aufbau:** 10 Seeds 2410–2419, Tuning 2498, 1000 Schritte, FFN-Breite 1024.
- **Urteil** (`E/I-045-v2__20261007_112736.json`): NK BESTANDEN; H1 SZ_BESSER (+0,1178 bpc, Holm-p 9,87e-05); H2 UNTERSCHIED (D_z2−Sz +0,0752 bpc [+0,0431; +0,1073]); H3 AKTIVIERUNG (+0,0426 bpc). `["B"]` D_gelu 3,5203, D_z2 3,4777, Sz 3,4025.
- **Einschränkungen:** nur 1000 Schritte, d = 256 (Frühregime); **durch I-045-v3 und v4 relativiert**.

#### I-045-v3 (Raven, Seeds 2600–2607, NK 2608/2609, Tuning 2698)
- **Frage:** Hält der Vorsprung Sz vs D_z2 bei mehr Schritten (T = 1000/4000/16000) und Breite (d = 256/512)?
- **Urteil** (`E/I-045-v3__20261026_052958.json`): H1a H0 (D_z2 besser, d = 256, −0,1060 bpc), H1b H0 (d = 512, −0,0238), H2 WAECHST (+0,0727 bpc, p 7,92e-05).
- **Zahlen** `urteil["B"]`: d256 T16000 Sz 2,209, D_z2 2,103; d512 T16000 Sz 2,177, D_z2 2,153, D_gelu 2,106.
- **Einschränkung:** Lernrate nur bei T = 4000 getunt. **Deutung korrigiert:** LB 28.10. „NACHTRAG zu I-045-v3 H2“ (V = D_z2 − Sz, positives V = Sz besser; über d gemittelt holt Sz auf; bei d = 256 verliert Sz, bei d = 512 holt Sz auf).

#### I-045-v4 (Raven, FLOP-gleich, Seeds 2620–2627, Tuning 2699)
- **Urteil** (`E/I-045-v4__20261027_033627.json`): H1 H0 (Df_z2 besser, −0,0808 bpc); H2 H0 (Lk_z2 besser, −0,0879 bpc). `["B"]` T16000: Sz 2,178, Df_z2 2,097, Df_gelu 2,086, Lk_z2 2,090, D_z2 2,163; Sz 43 k FFN-Parameter gegen 2,38 M (LB 27.10.).
- **Aussage:** Bei gleichen Matmul-FLOPs verliert Fastfood gegen dichte und Niedrigrang-FFNs; Vorteil nur Speicher (LB: „Sz tauscht Rechenzeit gegen Speicher“).

#### I-045-v5 (Raven, Seeds 2840–2847, Tuning 2891, 324 Aufgaben)
- **Frage:** Nachprüfung v3/v4 mit Datenmenge, Lernrate je T, ideal gleichen Operationen (Di_z2).
- **Urteil** (`E/I-045-v5__20261028_141022.json`): NK BESTANDEN; H1a/H1b SZ_BESSER (Di_z2−Sz +0,0781 bpc bei d = 256, +0,1082 bei d = 512); H2a/H2b VORSPRUNG_VERSCHWUNDEN (D_gelu−Df_z2 −0,0203 / −0,0137); H3 GROESSERE_LUECKE (+0,0548 bpc); H4 WAECHST_BEI_WENIGER_DATEN (+0,0854 bpc).
- **Einschränkungen:** Operations-Zählung „ideal“ (FWHT O(N log N)); Torch-FWHT bei Batch 1 6,7–8× langsamer (LB 28.10., „w12“); Aussage über Operationen und Speicher, nicht Zeit.

#### I-047 „Tensor-Train-FFN“ (Raven, Seeds 2680–2687, Tuning 2693)
- **Urteil** (`E/I-047__20261028_082024.json`): H1 H0 (Df_gelu −0,0605 bpc besser als TT_z2), H2 H0 (Lk_z2 −0,0587), H3 QUADRAT_TRAEGT (TT_gelu − TT_z2 +0,0395 bpc [+0,0309; +0,0481]). `["B"]` T16000: TT_z2 2,148, Df_gelu 2,088, Sz 2,176.
- **Aussage:** Kein Rechenvorteil bei gleichen FLOPs; robuster Nebenbefund: z² schlägt GELU im Tensornetz.

#### I-049 „Hourglass + LRU“ (Raven, Seeds 2900–2909, Tuning 2990)
- **Urteil** (`E/I-049__20261028_034057.json`): H1 H0 (V = −0,0554 bpc, 0/10 Seeds positiv); H2 SCHRUMPFT (Δ −1,0218 bpc). `["B"]` T16000: FF 2,077, HGLRU 2,132; T2000: FF 3,351, HGLRU 2,385.
- **Aussage:** Frühregime-Effekt; Effizienzaussagen nur bei vollem Training.

#### T-006 (Projekt A, Chatbot-Adapter, Kap. 10)
- **Frage:** Wie wächst der Gewinn des QIRE-Adapters bei L = 10 → 20 → 40 Lagen, und erreicht qire_L40 lora_r1?
- **Aufbau:** LLäMmlein-120M, Alpaca-GPT4-deutsch, q_proj/v_proj (24 Matrizen), 300 Schritte, Seeds 60001–60008, Tuning 60401/60402; Arme basis, qire_L10 (1.920 Parameter), qire_L20 (3.840), qire_L40 (7.680), lora_r1 (30.720), qire_L10_600 optional (außerhalb Holm); Holm über K1–K3 (`ENTWURF_T006_SKALIERUNG.md`).
- **Urteil** (PT „7. Oktober — T-006 Kernauswertung“): Positivkontrolle bestanden; K1 STRENG_MONOTON; K2 LORA_BESSER; K3 SAETTIGT_UNTER_WURZEL.
- **Zahlen:** Val-Verlust (nats/Token) basis 2,5616, qire_L10 2,4111, qire_L20 2,4061, qire_L40 2,3931, lora_r1 2,2886 (PT; Rohdaten `UEBERARBEITUNG_2026-09-23/A/results/experiments/T-006__20261006_225435.json`, `records[].val_verlust`; Mittelwerte stimmen). K2: qire_L40 − lora_r1 = +0,1045 (0/8 Seeds besser, Holm-p 0,0078). K3: b = 0,081 [0,078; 0,084] gegen 0,5. Anteil am LoRA-Gewinn: L10 55 %, L20 57 %, L40 62 %.
- **Einschränkungen:** Rohdaten-JSON hat leeres Feld `analysis` (Auswertung nur im Tagebuch); `qire_L10_600` nur 1/8 (`results/t006_zwischenstand/T-006_wiederaufnahme.json`, Wert 2,3999), keine Aussage zu Budget- gegen Strukturgrenze; Lernrate L20/L40 am untersten Gitterwert; Verlust ≠ Chatqualität; ein Modell, ein Datensatz.

#### I-043-1B (Kap. 10.3, Raven GPU)
- **Frage:** Ist ein Fastfood-Adapter mit Born-Quadrat (FF) bei gleicher Parameterzahl besser als LoRA beim Feinabstimmen von LLäMmlein 1B (q_proj, v_proj)?
- **Aufbau:** Vorregistriert 27.10. (LABORBUCH), Volllauf Raven GPU ab 29.10., Seeds 2670–2674, 6000 Schritte (24,58 Mio Tokens), deutsche Wikipedia; Arme basis, L16 (2.252.800), L_budget (LoRA r=4, 563.200), FF (574.464, +2,0 %), FF_gelu; 12,6 GPU-Stunden (`gpu_stunden`).
- **Urteil** (`E/I-043-1B__20261116_222534.json`): NK BESTANDEN; H1 H0 (L_budget sicher besser als FF); H2 BORN_TRAEGT.
- **Zahlen:** `urteil["H1"]` d −0,0022 nats [−0,0030; −0,0014], n 5, p_Holm 0,998; `["H2"]` d +0,0025 [+0,0016; +0,0033], p_Holm 0,00345; `["H3"]` FF gegen L16 −0,0056 [−0,0059; −0,0052] (L16 besser); `["B"]` Test-Verlust basis 2,6846, L16 2,2808, L_budget 2,2841, FF 2,2864, FF_gelu 2,2888.
- **Einschränkungen:** Winzige Effekte (Größenordnung 0,002 nats); FF hat 68× mehr Adapter-FLOPs; ein Modell, ein Datensatz, ein Tuning-Seed, Rate bei ¼ der Schritte gesucht; Wikipedia teils im Vortraining; Wirkung klassisch (I-038). Das FEHLERBUCH (16.11., automatisch) enthält nur H1, „Was lernen wir daraus“ offen.

### 3.6 Weitere: Magie-/Clifford-Linie (Kap. 11, Absatz; Ressourcenaussage T-Gatter)

Die Linie zeigt: Magie (Nicht-Clifford-Winkel) trägt bei kleinen Aufgaben etwas, Clifford allein nicht; das ist eine Ressourcenaussage zu T-Gattern, kein Quantennutzen (KERNAUSSAGE §3). Alle Läufe MNIST/Fashion 16×16 (8 Qubits, 32 Winkel) bzw. Ziffern 8×8 (6 Qubits, 24 Winkel), Seeds siehe Spalte.

| ID | Frage (1 Satz) | Aufbau | Urteil (Rohlabel) | Zahlen mit Quelle |
|---|---|---|---|---|
| C-clifford (v1) | Wie viele Nicht-Clifford-Winkel braucht die Zelle auf 8×8-Ziffern? | Ziffern, Seeds 0–9 | C-1 HU, C-0 H1, C-2 H0 | `E/C-clifford__20260924_160847.json` `urteil["C-3"]` „M* = 8 von 24“; LB 24.09. „ein Artefakt, sauber gefangen“; Design später ersetzt |
| C-clifford-v2 | Dasselbe mit fairem Design | Ziffern, Seeds 10–19 | C-1 HU, C-0 H1, C-2 H0 | `E/C-clifford-v2__20260924_162826.json` `urteil["C-3"]` „M* = 0“ |
| C-mnist | Dasselbe auf MNIST | Seeds 10–19 | C-0 H1; C-1 H0; C-2 HU | `E/C-mnist__20260924_181325.json` `urteil["C-3"]` M* = 1, M50 = 2, M90 = 12; LB 24.09. 19:15: voll 0,9385 ± 0,0035, k2 0,9208 |
| C-fashion | Replikation auf Fashion | Seeds 10–19 | C-0 H1; C-1 HU; C-2 HU | `E/C-fashion__20260924_214236.json` `urteil["C-3"]` M50 = 0, M90 = 4; LB: Referenzfehler (Nachtraining) entdeckt |
| C-bewusst | Clifford-bewusstes Training | Ziffern, Seeds 20–29 | B-1 H0; B-2 HU | `E/C-bewusst__20260924_185324.json` |
| C-referenz | Verzerrt die zweite Trainingsphase die Referenz? | Seeds 30–39, MNIST+Fashion | R-1 HU; R-2 HU (Vorbedingung); R-3 H1 | `E/C-referenz__20260924_234210.json` `urteil["R-1"]` MNIST d −0,03 pp; `urteil["R-2"]` MNIST Gm*(4) 0,59 [0,3; 0,77]; LB: R-3 Artefakt, verworfen |
| C-skala | Wächst der Magiebedarf langsamer als n·L? | MNIST, 6/8/10 Qubits, Seeds 120–129 | S-1 H1; S-3 HU | `E/C-skala__20260925_044543.json` `urteil["S-1"]` d +0,137 G, Holm ja |
| C-skala-v2 | Mit stabiler Referenz | Seeds 220–229 | S-1 HU; S-3 HU | `E/C-skala-v2__20260925_071112.json` `urteil["S-1"]` d −0,079 G (KI −0,161…+0,003, p_rechts 0,9346); LB: Hinweis löst sich auf |
| V-kompass | Qubit-Reihenfolge nach Mutual Information (DMRG-Idee) | MNIST, Seeds 0–7 | V-1 HU („besser, aber < 10 %“); V-2 HU | `E/V-kompass__20260924_170203.json` |
| I-001 | Rangfolge der Winkel nach Verlust | Ziffern, Seeds 30–39 | P-0 H1; P-1 HU; P-2 H1 | `E/I-001__20260924_194416.json` `urteil["P-2"]` +0,294 G, p 0,0273 |
| I-002 | Sagt die Stabilisator-Entropie den Rundungsverlust voraus? | Seeds 10–19 | S-1 H0 (|ρ| 0,26 < 0,3); S-2 HU | `E/I-002__20260924_193507.json`; PK gerundet max |M2| 4,7e-15 |
| I-003 | Magie-Konzentration als Kennzahl der Aufgabe | Ziffern, Seeds 60–69 | T-1 HU; T-2 HU | `E/I-003__20260924_220426.json` `urteil["T-1"]` (Positivkontrolle scheitert am Lernverfahren, LB 24.09. 22:10) |
| I-004 | Clifford-Gerüst + 4 Magiewinkel von Anfang an | Ziffern, Seeds 80–89 | R-0 H1; R-1 HU; R-2 HU; R-3 HU | `E/I-004__20260924_235757.json` `urteil["R-1"]` G = 0,71, KI 0,47…0,96, Holm-p 0,1934 |
| I-004-mnist | Dasselbe auf MNIST, n = 500/10.000 | Seeds 160–169 | R-1 H1; R-2 H0; R-3 H0 (Gegenrichtung) | `E/I-004-mnist__20260925_172251.json` (und `_230020`) `urteil["R-1"]` G = 0,69, Holm-p 0,0059; `["R-3"]` −0,222 G, p 0,0029 |
| I-005 | Findet diskrete Suche reine Clifford-Schaltungen? | MNIST, Suche gegen Zufall/k0 | Q-0 H1; Q-1 H1; Q-2 H1; Q-4 H1 | `E/I-005__20260928_120905.json` `urteil["Q-1"]` +2,56 pp (Holm 0,0059); `["Q-3"]` Suche 0,9352, voll 0,9344 |
| I-005-v2 | Suche gegen volles Training | MNIST/Fashion, 20+20 Seeds 300–349 | V-1 GLEICHWERTIG (MNIST); V-2 VOLL_BESSER (Fashion); V-3 H1 | `E/I-005-v2__20260928_203403.json` `urteil["V-1"]` −0,14 pp [−0,39; +0,11], Holm-p_TOST 0,0322; `["V-2"]` −1,31 pp; `["V-3"]` +0,73 pp |
| I-005-v3 | Schließen 8 Magiewinkel die Fashion-Lücke? | Fashion, Seeds 420–439 | M-1 VOLL_BESSER; M-2 H1; M-3 H1 | `E/I-005-v3__20260929_162054.json` `urteil["M-1"]` −0,43 pp [−0,63; −0,24]; `["M-3"]` +1,38 pp |
| I-036 | Ist die Clifford-Suche ein Walsh-Klassifikator? | MNIST 640–659, Fashion 660–679 | W-1/W-2 SUCHE_BESSER; W-3 H0; W-4 SUCHE_BESSER | `E/I-036__20261005_164224.json` `urteil["W-1"]` +5,59 pp; `["W-2"]` +3,00 pp; `["W-4"]` +0,93 pp |
| I-036-v2 | Trägt die Vorzeichenmaske? | 700–739 | M-1/M-3 SUCHE_BESSER; P-0F DURCHGEFALLEN | `E/I-036-v2__20261005_182417.json` `urteil["M-1"]` +1,93 pp; `["M-3"]` +2,36 pp; `["P-0F"]` +0,21 pp |
| I-036-v3 | Rang oder Form der Maske? | 760–799 | R-1 SUCHE_BESSER; R-2 ZUFALL_BESSER; R-3 SUCHE_BESSER | `E/I-036-v3__20261005_200505.json` `urteil["R-1"]` +1,22 pp; `["R-2"]` +1,32 pp; `["R-3"]` +0,49 pp (Anteil Rang 52 % MNIST) |
| C-hardware | Q3-Brücke: T-Zahl wächst linear in k | Rohdatei C-mnist | H-1 H1; H-2 beschreibend | `E/C-hardware__20260924_184246.json` `urteil["H-2"]` mnist grid_1e-3: T ≈ 30,9·k − 0,3 (R² 1,0000) |
| I-008 | siehe §3.4 | | A-1 HU; A-2 H0 | |
| I-020 | Gemeinsames Magie-Budget Kodierung + Schaltung | MNIST, Seeds 70–72 | G-1 H0 | `E/I-020__20260924_230045.json` `urteil["G-1"]`: Referenz 8.776 T / 0,940, keine Kombination ≤ 2.194 T; „dünn exakt“ k = 32: 4.372 T / 0,940 |
| I-015 | Magie-Kaskade 0→2→8 | MNIST, Seeds 90–94 | K-1 H1; K-2 „B+“ nur beschreibend | `E/I-015__20260924_234941.json` `urteil["K-1"]` 28 % der T von k2, diff +0,05 pp; `["K-3"]` mit Laden 113,7 % |
| I-015-hybrid | Stufe 0 klassisch | MNIST, Seeds 100–109 | H-1 H1; H-2 H1 | `E/I-015-hybrid__20260925_000945.json` `urteil["H-1"]` 902 T = 11,7 % von k2, 91,74 vs 91,68 %; `["H-2"]` +1,06 pp |
| I-015-hybrid-fashion | Replikation auf Fashion | Seeds 110–119 | H-1 H1; H-2 H1 | `E/I-015-hybrid-fashion__20260925_015647.json` `urteil["H-1"]` 1837 T = 23,9 %, +0,31 pp [+0,04; +0,57] |
| C-kodierung (nicht in Agenda) | Kostet exakte Amplitudenkodierung mehr T als die Lernschaltung? | 1 Seed | K-1 H1; K-2 NEIN | `E/C-kodierung__20260924_192627.json` `urteil["K-1"]` 7636 T > 989 T (Faktor 7,7) |
| I-024 | Magie gegen Datenmenge | MNIST, Seeds 100–109, n = 500/2.000/10.000 | D-0 H1; D-1 H0 (Gegenrichtung); D-2 H0 (Gegenrichtung) | `E/I-024__20260925_014438.json` `urteil["D-1"]` +1,26 pp, p 0,0186; `["D-2"]` −0,275, p 0,0420 |
| I-033 | Magie-Konzentration im Laden | MNIST, Seeds 140–149 | L-0 H1; L-1 H1; L-2 H1 | `E/I-033__20260925_030825.json` `urteil["L-1"]` top_48: 1479 T = 45,4 %, −0,57 pp (p_TOST 0,0010); `["L-2"]` +31,25 pp |
| I-034 | Gesamtbudget (Hybrid-Kaskade + Top-m-Laden) | MNIST, Seeds 210–219 | PK H1; G-1 H1; G-2 H0 | `E/I-034__20260925_052057.json` `urteil["G-1"]` kombi_m48: 174 T = 2,25 %, 91,94 % vs 91,63 %, d +0,31 pp [+0,12; +0,51] |
| I-034-fashion | Replikation | Fashion, Seeds 230–239 | G-1 H0; G-2 H1 | `E/I-034-fashion__20260925_075431.json` `urteil["G-1"]` kombi_m48: 958 T = 12,44 %, d −0,34 pp (Holm-p_NI 0,3633) |
| I-035 | Sagt die Aufgabenschwierigkeit den Magiebedarf voraus? | MNIST, Seeds 250–255 | P-0 H0; P-1/P-2/P-3/P-4 HU | `E/I-035__20260925_102309.json` `urteil["P-1"]` ρ −0,31, KI [−0,69; −0,10], p 0,4737 |

**Einschränkungen der Linie (gesamt):** I-015-hybrid und I-024 teilen MNIST-Seeds 100–109 (START.md §5; im JSON bestätigt); viele Läufe n = 3–10 Seeds; Referenz-Nachtraining-Problem (C-referenz); Positivkontrollen scheitern teils (I-003, I-035 P-0); Wirkung klassisch (Gottesman–Knill für Clifford).

---

## 4. Erkundung, kein Befund (Phase-2-Vortests, `INSTITUT/phase2/*`)

Alle nur Tuning-Seeds (900/901, 950), ein Seed oder wenige, keine Vorregistrierung als Messlauf. Nicht als Befund zitieren; höchstens als Hinweis mit Etikett „Erkundung“.

| Datei | Gegenstand | Ergebnis (wörtlich) |
|---|---|---|
| `runde1/W5_vortest.md` / `PRUEFUNG.md` | Bitflips auf gespeicherten Bits, Rotation gegen Clipping | Bei 4 Bit gleichauf, bei 2 Bit ist Clipping besser; g16 anfällig wegen vieler fp16-Skalen, nicht wegen fehlender Rotation; „Randnotiz (Skalen sind die Angriffsfläche)“ |
| `runde1/W6_vortest.md` | Orbit-Lloyd 8D, Kerdock, E8-Nachbau, synthetisch | Orbit-8D +1,240 dB, E8-Nachbau +1,125 dB gegen Lloyd-1D bei 2 Bit; reale 3-Qubit-Clifford-Gruppe liegt nicht in W(E8) (Spur irrational) |
| `runde1/W6_vortest2.md` | PTQ Byte-LM, Seed 950 | 2,10 bpw: Orbit-8D 2,5163, E8 2,5285, Hadamard+Lloyd 2,8169, Lloyd-1D 2,8472 Val-bpc (fp32 2,1415); Gewinn aus der 8D-Packung, nicht speziell Quantenstruktur |
| `runde2/W2_vortest.md`, `W2_entwurf.md` | Rate-Güte-Kurve im Byte-LM | T = 1000 unbrauchbar (Plateau 3,54); bei T = 3000 liegen Rotation und g16-8-Bit nah beieinander; „ein Seed“ (Basis der Vorregistrierung I-051) |
| `runde3/W4_vortest.md` | Rotation im Gradientenpfad, 4-Bit-Training | Kein Instabilitätssignal; Clipping vorn (+0,058 gegen fp32), had_fest +0,097, roh +0,105; zurückgestellt |
| `runde3/W7_vortest.md` | Quadrat-Familie unter 4-Bit-Quantisierung | Mit Hadamard sind alle Aktivierungen gleich; Kurtosis sagt den Verlust nicht voraus |
| Rauchtests `E/I-038-schnell`, `I-041-schnell`, `I-045-schnell` | Pipelineprüfung | NK/PK durchgefallen bzw. „zu wenige gepaarte Seeds“; **keine Befunde** |
| `E/C-diagnose-kopf__20260924_161334.json` | explorativ | Schlüssel `explorativ`, kein Urteil |

---

## 5. Noch ohne Ergebnis

| ID | Stand |
|---|---|
| T-ternaer-mehr | `wartet`, Modul nicht gebaut |
| I-053 (Strukturkopf-Replikation, CIFAR-100/SVHN/96 Epochen) | vorregistriert 02.12.2026, läuft auf Raven, kein Ergebnis im Repo |
| T-006 `qire_L10_600` | 1/8 Seeds |
| I-003-v2, I-010, I-037, B-paritaet | Agenda `idee` |
| V-fashion | Agenda `wartet` |
| Z-zne | `verworfen_papier` |

---

## 6. Kernaussagen mit Belegen (aktualisiert gegenüber KERNAUSSAGE 07.10.)

1. Die gelernte QIRE-Zelle ist von einer festen dichten Mischung (Haar) und von Fastfood-2 nicht zu unterscheiden (Gleichwertigkeit innerhalb ±0,5 pp); gelernte Winkel tragen nichts Messbares. Der Effekt ist klassisch erklärbar, also nur „quanten-inspiriert“. (I-038 H-A/H-B/H-C; I-041 H4; I-005-v2 V-1)
2. Der Vorsprung gegenüber Pixelmodellen kommt aus Mischung plus Nichtlinearität und wächst auf MNIST mit der Größe, nicht spezifisch aus dem Born-Quadrat: gegen die beste klassische Nichtlinearität bleibt nur +0,35 pp (MNIST) bzw. 0,00 pp (Fashion), bei gleichem Bitbudget GLEICHWERTIG, kein wachsender Vorsprung. (I-038 H-D/H-E/H-G; I-039-v2; I-041 H1/H2/H3; I-042 H2)
3. 110 reelle Parameter genügen für 80,46 ± 0,81 % auf MNIST 16×16, der Gewinn gegen eine klassische Referenz stammt aus der Struktur. (I-039 H1/H2; I-039-v2)
4. Die feste Struktur ersetzt eine 16,8-Mio-Parameter-Schicht auf Fashion-32×32 ohne Verlust und ist 3,6–19× bzw. 7–54× schneller als dicht ab N ≥ 4096 (CPU, 1 Thread), versagt aber auf Rohpixeln von CIFAR-10 (−6,3 pp), auch mit mehr Schichten. (I-042, I-042-r; I-044 H1/H2)
5. Hinter gelernten Merkmalen hält der Strukturkopf im CNN bei vollem Training (+0,96 pp gegen linearen Kopf bei 48 Epochen, ≈ 85× weniger Kopfparameter als der große dichte Kopf); der frühere Vorsprung war teils ein Budgeteffekt. (I-044-r H3, I-044-v3, I-044-v4)
6. Im Byte-Sprachmodell ist Fastfood + z² kompakter, aber nicht schneller oder besser bei gleichem Matmul-Rechenaufwand; bei ideal gleichen Operationen gewinnt es (+0,078/+0,108 bpc), und z² schlägt GELU im Tensornetz (+0,040 bpc). Der frühe „Sz schlägt dicht“-Befund war ein Frühregime-Effekt. (I-045-v2, I-045-v3, I-045-v4, I-045-v5, I-047, I-049)
7. Dichte Mischung verbessert die exakte Auslese (+3,5 pp), verschlechtert aber die Information pro Schuss (−0,20 Bit); ein gelernter Kompromiss ist mit 32.640 Parametern möglich, bei 384 Parametern nicht. (I-040-v2 H1/H4; I-046 H1; I-046-v2 H1–H3)
8. Beim Chatbot-Adapter wächst der Gewinn mit der Lagenzahl nur schwach (Exponent b = 0,081) und LoRA bleibt klar vorn; die Magie-/Clifford-Linie liefert Ressourcenaussagen (Magie-Konzentration, 2,25 % der Hardware-T auf MNIST), die auf Fashion nicht replizieren. (T-006 K1–K3; I-034, I-034-fashion; C-mnist, C-fashion, I-005-v2)

**Nicht belegt / widerlegt** (mit ID): Quantenvorteil der Zelle (I-038); Born-Quadrat als generell bessere Nichtlinearität (I-038 H-G, I-039-v2, I-041 H3, I-042 H2); Struktur auf CIFAR-Rohpixeln (I-042-r H1, I-044 H1); Fastfood spart Rechenzeit im Sprachmodell bei gleichen Matmul-FLOPs (I-045-v4); Tensor-Train, Hourglass+LRU, Hadamard-Kompression schlagen die klassische Referenz (I-047 H1/H2, I-049 H1, I-048 H1); η = I/χ sagt den Schussbedarf voraus (I-040-v2 H3); strukturierte Messbasis dominiert bei 384 Parametern (I-046-v2).

---

## 7. Widersprüche und Unstimmigkeiten

### 7.1 Zwischen Dokumenten und neueren Läufen (Texte müssen angepasst werden)
1. **KERNAUSSAGE §1/§2 und GLIEDERUNG Kap. 6/10** nennen I-045-v2 („Sz 3,403 gegen D_gelu 3,520 bpc; Wechselwirkung Struktur × Quadrat“) als Ausnahme-Hinweis. I-045-v3 (H1a/H1b H0), I-045-v4 (H1/H2 H0) und I-045-v5 relativieren das stark (Frühregime; bei FLOP-gleich unterlegen).
2. **GLIEDERUNG Kap. 8** nennt I-044-v3 H1 H0 („Vorsprung ist Effekt knappen Trainings“) als letzten Stand. I-044-v4 (Seeds 2710–2719) sagt STRUKTUR_HAELT (+0,96 pp) und stuft v3 als Raten-/Überanpassungsartefakt ein.
3. **KERNAUSSAGE §4, START.md §4, GLIEDERUNG Kap. 10** führen T-006 als „Auswertung offen“; die Kernauswertung steht seit 7. Oktober im Projekttagebuch (nur `qire_L10_600` offen, 1/8). Das Rohdaten-JSON hat `analysis = {}`.
4. **KERNAUSSAGE/GLIEDERUNG** nennen I-043 „nicht vorregistriert“; seit 27.10. vorregistriert als **I-043-1B** (Raven GPU, Ergebnis seit 16.11. im Repo, §3.5).
5. **GLIEDERUNG Kap. 9** (I-046 „Kandidat für eigenen Befund“) kennt I-046-v2 nicht: bei 384 Parametern H0 in H1–H3.
6. **KERNAUSSAGE §3 / GLIEDERUNG:** „I-045 … Sz gegen D_z2 −0,075 bpc“ ist die Differenz Sz − D_z2; das JSON (`urteil["H2"]`) führt D_z2 − Sz = +0,0752 (Vorzeichenkonvention beachten).

### 7.2 Zwischen LABORBUCH und JSON
7. **I-045-v3 H2:** JSON-Label `WAECHST` (V = D_z2 − Sz, +0,0727), LB-Ergebnisabschnitt deutet „Vorsprung von D_z2 wächst, Sz überholt“. LB-Nachtrag 28.10. korrigiert das Vorzeichen (Sz holt über d gemittelt auf). Der ursprüngliche Ergebnisabschnitt und der `ergebnis`-Text in `agenda.json` („H2 WAECHST“) sind nicht angepasst.
8. **C-referenz:** LB-Überschrift „Verdacht widerlegt, Konzentration repliziert“; JSON: R-1 HU, R-2 HU (Vorbedingung), R-3 H1 (laut LB Artefakt der instabilen Fashion-Referenz). Die Replikation stützt sich auf die beschreibende G-Tabelle, nicht auf ein bestandenes registriertes Kriterium.
9. **C-skala (v1) gegen C-skala-v2:** v1 `urteil["S-1"]` H1 (Holm ja, d +0,137 G); v2 HU (d −0,079 G). Der v1-Hinweis ist durch v2 zurückgenommen (LB 25.09.); nicht als Befund zitieren.
10. **C-clifford v1 gegen v2:** M* = 8 von 24 (v1) gegen M* = 0 (v2); v1 hatte ein Design-Artefakt (LB 24.09.).
11. **I-042 H4 Fashion:** KERNAUSSAGE/LB „4–19×“; JSON `urteil["H4-Fashion"]` min 3,58, max 19,39 (also ≈ 3,6–19,4×).
12. **I-038 `urteil["B-…"]`:** Cayley − QIRE steht als „+1,61 / +1,35 pp bei 35210 vs 2602 Parametern“; im Rauchtest `I-038-schnell` steht `+nan`; Rauchtest nicht zitieren.
13. **I-004-mnist:** zwei JSONs mit identischen Urteilen (LB erklärt es als Neustart); bei Zählungen nicht doppelt rechnen.

### 7.3 Interne Auffälligkeiten
14. **Agenda-Notizen veraltet:** `notiz` bei I-045-v2 sagt „Freigabe von Malte steht aus (Lauf nicht gestartet)“, obwohl `erledigt`; `wartet_auf: malte` bei erledigten Läufen (I-045-v4, I-044-v4, I-046-v2, I-047, I-049, I-048, I-045-v5, T-ternaer-butterfly); Feld `ergebnis` bei vielen erledigten Punkten `null` (nur die Raven-Läufe haben es).
15. **START.md §5 bestätigt:** I-015-hybrid und I-024 teilen MNIST-Seeds 100–109 (JSON); I-015-hybrid war als „frisch“ vorregistriert. Außerdem nutzt der Rauchtest `I-038-schnell` die Seeds 2090/2091, die laut LB 06.10. (I-039-Vorregistrierung) Tuning-Seeds 2090–2092 von I-039 sind (kein Messlauf betroffen).
16. **I-048:** NK-Zeile Fashion `had2 6,23 %` liegt unter der Zufallsrate 10 %; die NK prüft nur eine obere Schwelle (14 %). Außerdem zählt `quant_rows(bits=2)` nur 3 Stufen (LB-Vorbehalt), die Bitbuchhaltung ist also zu Ungunsten der Quantisierungsarme schief.
17. **T-ternaer-butterfly:** Differenzen im JSON als Bruchteile (−0.5854 = −58,5 pp); bfly_tern_quad liegt 56,6 pp unter der Identität (Trainingsversagen), daher kein Geometriebefund.
18. **T-006 (Projekttagebuch):** Lernrate L20/L40 = 0,0003 am untersten Gitterwert; Rohdaten „Rand innen“, `q_summary` „unten“ (ungeklärt); Messzeit 13,5 h gegen vorregistrierte 8,2–9,0 h (Ursache nicht geprüft).
19. **I-050/I-051/I-043-1B (erledigt):** Ergebnisse liegen im Repo (`ergebnisse/I-050`, `I-051`, LABORBUCH 03.11.2026). kap04_methode.md nennt sie noch „ohne Ergebnisse, nicht verwendet“ und kap09_10/audit.md §10.3 „offen“; anpassen.
