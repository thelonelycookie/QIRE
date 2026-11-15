# Zahlen-Audit kap05_06, kap07_08, kap09_10, kap11_fazit

*Stand 15.11.2026. Geprüft: Wert, Einheit, Vorzeichen, Richtung gegen `INSTITUT/ergebnisse/*.json` (`urteil[…]`), `LABORBUCH.md`, `spicker/rechnung.json`, Projekttagebuch (T-006). Alle Zahlen der vier Dateien durchgesehen; unten Gruppen mit gleicher Quelle. Texte nicht committet.*

## Korrekturen (5)

| Zahl | Datei | Quelle | Befund |
|---|---|---|---|
| „+0,412 Bit und +1,176 pp gegenüber der besten festen Basis“ (I-046) | kap09_10 §9.3 | I-046 `urteil["H1"]`, `["H2a"]`, `["H2b"]`; LB 07.10. I-046 ERGEBNIS | **korrigiert.** H1 ist L100 gegen L0 der gelernten Familie (+0,412 Bit, dabei −1,176 pp Genauigkeit), kein Vergleich mit der festen Basis. Gegen feste Basen: H2a +0,2529 Bit (gegen Identität), H2b +2,48 pp (gegen Haar). Text umgeschrieben |
| „−1,320 pp und −0,1518 Bit gegen die feste Basis“ (I-046-v2) | kap09_10 §9.3 | I-046-v2 `urteil["H2"]`; LB 28.10. („ff gegen voll“) | **korrigiert.** H2 vergleicht Fastfood (384 P.) gegen die volle gelernte Basis (32.640 P.), nicht gegen die feste |
| „16 Seeds“ (Abb. 7b, I-045-v5) | kap09_10 Abb. 7 | I-045-v5 `seeds` = 2840–2847 | **korrigiert** auf 8 Seeds |
| „etwa 85-mal weniger Kopfparameter“ | kap07_08 §8.2 | I-044-v2 `urteil["B"]`: 4239370 / 49162 = 86,2 | **korrigiert** auf 86 |
| „drei Volltexte“ | kap11 §11.3 | `neuheit_volltext.md` (3 engste + Primer + Jafari), kap03-Kopfkommentar „fünf“ | **korrigiert** auf fünf |

Zusätzlich nur klargestellt (Zahl stimmt): kap05_06 §6.4 −0,1060 bpc mit Zusatz „Differenz dicht minus Fastfood, negativ = dicht besser“; Q-Kommentar I-041 H2-Fashion nennt jetzt den JSON-Schlüssel.

## Bekannte Zweifelsfälle

| Fall | Ergebnis |
|---|---|
| I-045-v3 H2 WAECHST (+0,0727) | Im Text nirgends zitiert, gut so. V = D_z2 − Sz, positiv = Sz besser; über d gemittelt holt Sz auf (V1000 −0,1375, V16000 −0,065; je d gegenläufig, LB-Nachtrag 28.10.). Nachgerechnet aus `urteil["B"]`. ok |
| I-045-v3 H1a −0,1060 / v4 H1 −0,0808 bpc | Konvention dicht − Fastfood in bpc (kleiner = besser). Negativ = dicht besser; passt zu B (D_z2 2,103 < Sz 2,209; Df_z2 2,097 < Sz 2,178). Richtung im Text richtig, ok |
| I-045-v5 H1a/H1b +0,0781/+0,1082 | Di_z2 − Sz, positiv = Sz besser (Di_z2 2,254 > Sz 2,176). Text „Fastfood vorn“ richtig, ok |
| I-045-v5 H2a/H2b −0,0203/−0,0137 | d = D_gelu − Df_z2, negativ = D_gelu besser (2,070 gegen 2,091 bei d=256) bzw. gleichwertig bei d=512. Der z²-Vorsprung gegen GELU ist weg. Text „nicht mehr da“ richtig, ok |
| I-041 H2 Fashion +0,44 pp | steht auch im JSON (`urteil["H2-Fashion"]`, HU, p_Holm 0,084). Text „unentschieden“ richtig, ok |
| Kap. 11 „+0,078/+0,108 bpc“ | In kap11 nicht enthalten; steht in kap05_06 §6.4 und kap09_10 §10.1 als +0,0781/+0,1082, stimmt mit I-045-v5 H1a/H1b |
| „2,25 % der T-Gatter“ (I-034) | `urteil["G-1"]` I-034: kombi_m48 174 T = 2,25 % von 7698 T. ok. Fashion: 12,44 %, H0 (`I-034-fashion urteil["G-1"]`) ok |
| „etwa 1.700-mal“ (Kap. 9.4) | 42991616 / 25000 = 1719,7; aber Text vergleicht 25.000 Gatter mit 43 Mio klassischen Schritten (`teil2` n=20). ok (gerundet) |

## Übrige Zahlen (alle ok)

| Zahl(en) | Datei | Quelle | Status |
|---|---|---|---|
| NK 10,0/10,2 %; 2602 Param.; +0,18/+0,10 pp; KI [+0,05; +0,31]; +0,22/+0,07; +0,09/+0,01; Cayley +1,61 pp, 35210 | kap05_06 §5 | I-038 `urteil["NK"]`, `["H-A-…"]`, `["H-B-…"]`, `["H-C-…"]`, `["B-MNIST"]` | ok |
| 32×32 +0,07/+0,10 pp | kap05_06 §5.2 | I-041 `urteil["H4-MNIST"]`, `["H4-Fashion"]` | ok |
| H-F −0,04/−1,11 pp, 10 Seeds | kap05_06 §5.2 | I-038 `urteil["H-F-…"]` | ok |
| −0,14 [−0,39; +0,11], −1,31 pp | kap05_06 §5.2 | I-005-v2 `urteil["V-1"]`, `["V-2"]` | ok |
| +2,84 [+2,72; +2,95], +1,43; +2,21, +1,27 | kap05_06 §6.2 | I-038 `urteil["H-D-…"]`, `["H-E-…"]` | ok |
| +4,33 [+4,13; +4,52], +1,93; +1,64; +0,44 (HU) | kap05_06 §6.2 | I-041 `urteil["H1-…"]`, `["H2-…"]` | ok |
| 80,26 gegen 80,65 %, −0,39 pp, ±1 pp | kap05_06 §6.2, kap07_08 §7.1 | I-039-v2 `urteil["H1"]` | ok |
| +5,61 pp (110 Param.) | kap05_06, kap07_08 | I-039 `urteil["H2"]` | ok |
| +0,35 [+0,27; +0,43], 0,00 pp (Gegner haar_abs = Betrag) | kap05_06 §6.3, kap11 | I-038 `urteil["H-G-…"]` | ok |
| −0,07, −0,57 pp | kap05_06 §6.3 | I-041 `urteil["H3-…"]` | ok |
| +0,34/−0,36; −3,18/+0,57 pp | kap05_06 §6.3 | I-042 `urteil["H2B-C-…"]`, `["H2B-D-…"]` | ok |
| 3,4025/3,5203 bpc, 1000 Schritte | kap05_06 §6.4, kap09_10 | I-045-v2 `urteil["B"]`, `["H1"]` (+0,1178, Holm-p 9,87e-05) | ok |
| +0,0395 [+0,0309; +0,0481], 0,040 | kap05_06, kap09_10, kap11 | I-047 `urteil["H3"]` | ok |
| Sz 2,209, D_z2 2,103; −0,0808/−0,0879 | kap09_10 §10.1 | I-045-v3 `urteil["B"]`; I-045-v4 `["H1"]`, `["H2"]` | ok |
| 2,385/3,351; 2,132/2,077 | kap09_10 §10.1 | I-049 `urteil["B"]` | ok |
| Sz 2,178; 43 k gegen 2,38 M | kap09_10 §10.1 | I-045-v4 `urteil["B"]`; LB 27.10. Tabelle | ok |
| 110 Param., 80,46 ± 0,81 %, 74,84 %, 882/3046 Bit | kap07_08 §7.1, kap11 | I-039 `urteil["H1"]`, `["H2"]`, `["PK-2"]` | ok |
| 16.793.600; 89,16/88,93; +0,23; 3,58–19,39 | kap07_08 §7.2 | I-042-r `urteil["H1-Fashion"]`, `["B-Fashion"]`; I-042 `["H4-Fashion"]` | ok |
| +0,146 pp, −2,758 pp, −1,686 bpc; 86,495/89,253; NK 6,23 %; 3 Stufen | kap07_08 §7.3 | I-048 `urteil["H1\|…"]`, `["B"]`, `["NK\|fashion"]`; LB 28.10. | ok |
| cliff0 −4,37 pp; +6,5 pp; 64/3.278 Bit; 33,06 % | kap07_08 §7.4 | T-ternaer `urteil["T-1"]` (−0.0437), `["T-3"]` (+0.0648); LB 07.10., 28.10. | ok |
| 48,97 gegen 55,31, −6,33; −5,63, −1,50 | kap07_08 §8.1, kap11 | I-042-r `urteil["H1-CIFAR"]`, `["B-CIFAR"]`; I-044 `["H1"]`, `["H2"]` | ok |
| 74,33/72,44; 49.162/4.239.370; +0,83; −0,51 | kap07_08 §8.2 | I-044-r `urteil["B"]`; I-044-v2 `["B"]`, `["H1a"]`; I-044-v3 `["H1"]` | ok |
| 82,30/81,34, +0,96 [+0,71; +1,21]; +0,59; 70,58/72,83; +3,20 | kap07_08 §8.2, kap11 | I-044-v4 `urteil["H1"]`, `["H2"]`, `["H3"]`, `["B"]` | ok |
| 0,959/0,967; 0,924/0,938; H0 Parität | kap09_10 §9.1 | LB 24.09. I-008 Tabelle (S=1.000, exakt); `I-008 urteil["A-2"]` | ok |
| +3,5 pp, +0,201 Bit, 10/10, Holm-p 0,0039, ρ 0,7, p 0,9333, Seeds 2150–2159 | kap09_10 §9.2, kap11 | I-040-v2 `urteil["H1"]`, `["H3"]`, `["H4"]` | ok |
| 32.640 Param.; 384 Param.; H1–H3 H0, p_Holm 1; Holm-p 0,00293 | kap09_10 §9.3 | I-046 `["H1"]`; I-046-v2 `["H1"]`–`["H3"]` | ok |
| 2,54 Bit; 5–8 und 16 Schüsse; 210 Mio.; 43 Mio.; 25.000 | kap09_10 §9.4 | `spicker/rechnung.json` teil3 `I_noetig_bit` 2,536, `min_schuesse`; teil2 n=20 | ok |
| T-006: 2,5616; 2,4111; 2,4061; 2,3931; 2,2886; +0,1045; 0/8; p 0,0078; b = 0,081 [0,078; 0,084] | kap09_10 §10.2 | Rohdaten T-006 `records[].val_verlust` (Mittel nachgerechnet); Tagebuch 7. Oktober K1–K3 | ok |
| 1B-Modell, gestartet 29.10. | kap09_10 §10.3 | LB (Volllauf gestartet 29.10.2026) | ok |
| 2,25 % T-Gatter | kap11 §11.2 | I-034 `urteil["G-1"]` | ok |
| 16,8 Mio.; N ≥ 4096; +0,5 pp ±; 20/15/10/8 Seeds in Texten und Abb.-Unterschriften | kap05_06–kap11 | jeweiliges `seeds`/`n` im JSON | ok |

Nicht auffindbar: keine Zahl. Hinweis: I-008 A-2 im JSON lautet „H0: born signifikant besser“; der Text „Parität schlägt Born nicht (H0)“ ist inhaltlich richtig. Abbildungen selbst (PDF) nicht geprüft, nur ihre Unterschriften.

## Runde 2

*Stand 15.11.2026. Geprüft: alle seit a09dfbc neuen oder geänderten Zahlen und Sachaussagen in kap01–kap04, kap05_06–kap11, ueberblick.md und Bildunterschriften gegen `INSTITUT/ergebnisse/*.json` (`urteil`), LABORBUCH, `seeds.json`, `START.md`, Abteilungs-Code (Teststatistik). Nichts committet.*

### Korrekturen (4)

| Stelle | Befund | Korrektur |
|---|---|---|
| kap04 §4.4 „Seit den Läufen ab I-036“ | `seeds.json`: Block 2000er ab I-038; I-036-v2/v3 nutzten Seeds 750–815 | „Seit I-038“ |
| kap04 §4.5 „Messphysik (I-046-v2)“ | exakter Wilcoxon, n = 10, gilt auch für I-040-v2 und I-046 (Holm-p 0,0039 und 0,00293 = Vielfache von 1/1024) | Klammer ergänzt |
| kap07_08 §7.1: „großer dichter Kopf war unregularisiert, also ein schwacher Gegner“ | nicht belegt; LB I-044-v2: Kreg (regularisiert) ist noch schlechter als Kd | ersetzt durch „sogar schlechter als ein linearer Kopf“ (LB: Kd −1,2 pp gegen Klin) |
| kap07_08 §7.2: Niedrigrang-Gegner „war wohl schlecht eingestellt und zählt nicht“ | Arm K ist nach Code nur eine Rang-Budgetkontrolle (Budget von E), Einstellung nicht belegt | neutral als „Niedrigrang-Kontrolle mit dem Parameterbudget der trainierten Variante“, Wertung gestrichen |
| kap05_06 §5.1 „höchstens +0,2 pp“ | H-B MNIST +0,22 pp | „etwa +0,2 pp“ |

### Neue Zahlen, geprüft und ok

| Zahl | Quelle |
|---|---|
| 79,4 % (lineare Schicht, Pixelgruppen); 66,34 % (Niedrigrang) | I-039-v2 `urteil["Z"]` k1_lin; I-042-r `urteil["B-Fashion"]` K |
| 118 Parameter (Gegner), 110 (Zelle), 882/3046 Bit, ±0,81 = Standardabweichung | LB I-039-v2 Arme; I-039 `H1`, `H2`; Code `mnist100.py` (sd, ddof = 1) |
| 49,7 k / ≈ 10 k Kopfparameter; +0,59 pp, Epochenreihe | LB I-044-v4/I-044-v2 Arme; I-044-v4 `urteil["H2"]` (n = 10) |
| −5,63 pp (3 Strukturschichten gegen dichte Schicht) und −1,50 pp (gegen eine Strukturschicht), je 5 Seeds | I-044 `urteil["H1"]`, `["H2"]`, Seeds 2300–2304 |
| ρ = +0,7, p = 0,93, 5 Arme, Erwartung negativ | I-040-v2 `urteil["H3"]`; LB I-040-v2 „H3 … einseitig ρ < 0 (nur 5 Punkte)“ |
| Zielkonflikt (H4), +0,201 Bit, 10/10; I-046 H1 +0,412 Bit/+1,176 pp; I-046-v2 −1,320 pp/−0,1518 Bit | I-040-v2 `H1`, `H4`; I-046 `H1`; I-046-v2 `H2` |
| ±0,02 bpc (I-045-v5), I-045-v5 +0,0781/+0,1082 | I-045-v5 `H1a`, `H1b`, `H2b` |
| I-047 H1/H2 und I-049 H1 widerlegt (neue Aussage „weitere Bauformen schlagen die dichte Referenz nicht“) | I-047 `H1`, `H2`; I-049 `H1` |
| NK-Band 5–15 % | LB/Code (Band 0,05–0,15) |
| Wilcoxon n = 5: kleinster p 1/32; n = 10: 1/1024 | `struktur_gross.py` Kopf; `statistik.kleinster_p` |
| Seeds 310–319 (T-ternaer/I-005-v2), 100–109 (I-015-hybrid/I-024), Raven-Läufe, I-043-1B ab 29.10., I-050/I-051 ohne Ergebnisse | `seeds.json` `ausnahmen`; LB „Gerechnet auf MPCDF Raven“; START.md Z. 36–37 |
| Wilcoxon I-038 „in Gegenrichtung zu klein“ | START.md Z. 44; `struktur_aequivalenz.wilcoxon_einseitig` |
| Kap. 11.1-Tabelle (16,8 Mio./+0,23; +0,59; −6,33; −2,758/−1,686; 3,6–19×; −0,0808; +0,35/0,00; +3,5 pp) | stimmt mit Kap. 5–10 überein, Quellen wie Runde 1 |
| Überblick (16,8 Mio. Parameter, mehrfach schneller, kleines dichtes Modell gewinnt bei Bytes) | stimmt mit Kap. 7, 8, 11 überein |

### Widersprüche zwischen Kapiteln
Keine gefunden: Kap. 11.1, Fazit und Überblick stimmen mit Kap. 5–10 überein (Zahlen und Richtung). Abb. 4a-Unterschrift (I-039-v2, gleiches Bitbudget) passt zu Kap. 7.1.

### Nicht belegbare Aussagen
Bereits als `[PLATZHALTER Malte: …]` markiert (Kap. 1: Erwartung; Kap. 4.7: Anlass, eigene Ideen, Raven-Zugang). Keine weiteren erfundenen Motive gefunden; „Mich interessierte …“ (Kap. 1) bleibt als Formulierung aus Runde 1 stehen, Anlass steht im Platzhalter. Abbildungen (PDF) nicht inhaltlich geprüft, nur Unterschriften.
