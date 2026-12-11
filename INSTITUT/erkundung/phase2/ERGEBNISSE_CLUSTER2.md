# Phase 2, Cluster 2 (Born-Sampling): Rauchtests auf Tuning-Seeds 950–952

Erkundung, kein Befund. Keine Vorregistrierung, kein Eintrag in agenda.json oder LABORBUCH. Skripte in `INSTITUT/erkundung/phase2/` (`K10.py`, `P1.py`, `TR17.py`, `L15.py`, `TR02.py`, `TR01.py`, `TR13.py`), Rohdaten `INSTITUT/erkundung/roh/phase2_<ID>_s<seed>.json`. Hilfen: `_gemeinsam2.py`, `_lm2.py`; Baustein `labor/qire_bausteine/born_sampling.py` (zeilenweises Ziehen in `_gemeinsam2.py` nach derselben Formel, auf Erwartungstreue geprüft). Differenz immer „A − B, positiv = besser“. Lernrate je Arm aus kleinem Gitter, Randwarnungen in den Rohdaten.

## Gesamturteil
| ID | Urteil | Kernzahl |
|---|---|---|
| K10 | rot | Byte-LM, S=h/4: Top-k 3,63 bpc (s950/951) gegen Born 4,29–4,48 |
| P1 | rot | MNIST, k=n/4: Born 0,857 gegen Top-k 0,982 und kleines dichtes Netz 0,977 |
| TR17 | rot | 25 %: Born 0,968/0,846 gegen kleines dichtes Netz 0,980/0,873 |
| L15 | gelb | Born-Verdrängung = H2O = Fenster (Differenz < 0,003 bpc); Test zu kurz |
| TR02 | gelb | Born-Auswahl = gleichverteilt (Diff. ≤ 0,002 Genauigkeit) |
| TR01 | rot | Born+Hadamard 2 %: 0,929 gegen Top-k+Fehlerrückführung 0,958 (MNIST) |
| TR13 | gelb | MNIST 30 %: Skizze 0,934 gegen Zufall 0,916; 10 %: 0,824 gegen 0,871; Fashion gleichauf |

Gemeinsame Lehre: Aktivierungen und Gradienten der echten Netze sind schief und dünn. Dann gewinnt das deterministische Top-k (verzerrt, aber nahezu exakt), und Born-Ziehen mit k Ziehungen hat bei k=n/4 noch 25 % Fehler (K10: Born 0,25, optimal 0,12, uniform 0,84, Top-k 0,009). Rotation macht dünne Vektoren dicht und verschlechtert Born und Top-k (K10 Born 0,25 → 0,47). Sie hilft nur dem gleichverteilten Ziehen (0,84 → 0,48) und der Gradientenkompression TR01 (uniform_rot ≫ uniform).

Werkbank-Befund geprüft (K10 und P1, echte Gewichte/Aktivierungen): Ausreißerkanäle fallen in A und W durchaus zusammen (K10: Spearman Kanalenergie a gegen ‖W₂-Zeile‖² 0,62; Überlapp Top-5 % 0,48 gegen 0,05 zufällig; P1 l2: 0,44; l1 Überlapp 0,0 bei Pixeln). Rotation hilft trotzdem nur gegen die gleichverteilte Kontrolle, nicht gegen Born oder Top-k, weil die Dünnheit der Aktivierung (relu², relu) die eigentliche Struktur ist und die Rotation sie zerstört. Im KV-Cache (L15) gibt es keine Ausreißerkanäle (Kurtosis 2,8), Rotation bringt dort nichts (2-Bit-Fehler 0,43 → 0,45).

Querbefund (nicht die Idee, aber nützlich): Top-k der Aktivierungen (Aktivierungssparsität) ist die starke Variante. P1 MNIST post hoc, k=n/4: Top-k 0,982 = dichtes Netz (0,982), 0,5 Prozentpunkte über dem kleinen dichten Netz gleicher Multiplikationen (0,977); Fashion: 0,799 gegen 0,877 (verliert, nach Training mit Top-k 0,877 = gleichauf). K10: Top-k mit h/4 Spalten 3,63 bpc ≈ dichtes Netz 3,65 und besser als das schmale dichte Netz 3,71 (s950). Das ist bekannte Technik (Deja Vu, CATS, TEAL); Auswahlkosten (Sortierung) sind in den Multiplikationen nicht gezählt.

## K10: Born-Stichprobe der FFN-Spalten (Byte-LM)
- Aufbau: 4 Lagen, d=96, h=512, relu²; zweite Matrix je Token nur über S=128 Spalten. 500 Schritte, Lernrate-Gitter bei 80 Schritten. FFN-Mult. je Token 2dh+2dS (62,5 % des dichten). Rotation: Vorzeichen + Hadamard, Zusatz h·log₂h = 4608 Additionen.
- Kontrollen: dicht_voll, schmal (h′=320, gleiche Mult.), Top-k (|a|, |a|·‖W‖), uniform, jeweils ± Rotation; optimal (DKM).
- Test-bpc (kleiner besser):

| Arm | s950 | s951 | s952 | Mittel |
|---|---|---|---|---|
| dicht_voll | 3,647 | 3,731 | 3,686 | 3,688 |
| schmal (gleiche Mult.) | 3,708 | 3,837 | 3,696 | 3,747 |
| top (|a|) | 3,627 | 3,631 | 4,262* (Nachlauf lr 0,0025: 3,705) | 3,63 / 3,65 |
| topk_opt | 3,628 | 3,628 | 4,390* (Nachlauf: 3,709) | |
| uniform | 4,293 | 4,706 | 4,494 | 4,498 |
| born (Idee) | 4,292 | 4,480 | 4,343 (Nachlauf: 4,077) | 4,372 |
| optimal | 3,953 | 4,371 | 4,480 | 4,268 |
| born_rot | 4,661 | 4,729 | 4,462 | 4,618 |
| optimal_rot | 4,362 | 4,244 | 4,410 | 4,339 |
| uniform_rot | 4,303 | 4,739 | 4,529 | 4,524 |
| topk_opt_rot | 3,699 | 3,696 | 4,062 | 3,819 |

  *Seed 952: Die Lernratenwahl bei nur 80 Tuningschritten traf für Top-k die falsche Rate (0,0144, Plateau). Die Nachläufe mit der Rate 0,0025 (Datei `phase2_K10_s952_nachlauf_lr0.0025.json`, nur Top-k und Born) zeigen: Top-k 3,705/3,709, Born 4,077. Die Tabelle behält die vorgesehene Auswahl; das Urteil ändert sich nicht.
- Differenz (Kontrolle − Idee, positiv = Idee besser): Top-k − Born = −0,66 (s950), −0,85 (s951), −0,37 (s952 Nachlauf). Born schlägt uniform bei s951 (+0,23) und s952 (+0,15), bei s950 gleichauf (0,001).
- Diagnose (trainiertes dichtes Netz, 4 Lagen × 3 Seeds, k=S): rel. Matrixfehler Born 0,25, optimal 0,12, uniform 0,84, Top-k 0,009; mit Rotation Born 0,47, optimal 0,38, uniform 0,48, Top-k 0,29. Kohärenz der Aktivierung 25–163.
- Urteil: **rot**. Lehre: Das relu²-FFN ist so dünn, dass Top-S nahezu exakt ist; Ziehen verschenkt das. Nächster Schritt: nur die Top-k-Variante weiterverfolgen (Aktivierungssparsität, Auswahlkosten messen), nicht Born.

## P1: Born-Sampling-Matmul als Inferenz (MLP 784-256-256-10, MNIST und Fashion)
- Post hoc am dicht trainierten Netz und mit Training (K10-Stil); k = n/8, n/4, n/2 in Schicht 1 und 2, Schicht 3 exakt. Mult. je Bild bei k=n/4: 69.120–71.200 gegen 268.800 dicht (Kern + Normen + Vorzeichen); Rotation zusätzlich ≈ 12.000 Additionen. Kontrolle gleicher Mult.: dichtes Netz 784-H′-H′-10 (H′≈85).
- Test-Genauigkeit, Mittel über 3 Seeds, k=n/4 (Einzelwerte in den Rohdaten, Streuung ≤ 0,01):

| Arm | MNIST | Fashion |
|---|---|---|
| dicht voll (268.800 Mult.) | 0,982 | 0,883 |
| dichtes kleines Netz, gleiche Mult. | 0,977 | 0,877 |
| post hoc Top-k (|a|) | 0,982 | 0,799 |
| post hoc Top-k (|a|·‖W‖) | 0,982 | 0,785 |
| post hoc Top-k + Rotation | 0,944 | 0,786 |
| post hoc uniform | 0,438 | 0,483 |
| post hoc Born (Idee) | 0,857 | 0,701 |
| post hoc optimal (DKM) | 0,914 | 0,754 |
| post hoc Born + Rotation | 0,474 | 0,458 |
| mit Training: Top-k | 0,982 | 0,877 |
| mit Training: Born | 0,924 | 0,752 |
| mit Training: optimal + Rotation | 0,877 | 0,762 |

  Bei k=n/2 post hoc: optimal 0,959/0,814, Top-k 0,982/0,875, dichtes kleines Netz 0,980/0,879.
- Urteil: **rot** (alle Seeds, beide Datensätze: Born liegt 6–12 Prozentpunkte hinter dem kleinen dichten Netz). Lehre: wie K10. Rotation zerstört die Sparsität (Matrixfehler Born 0,45 → 0,82). Nächster Schritt: keiner für Born; Top-k ist die Variante für ReLU-Netze (nur MNIST trägt, Fashion braucht Training mit Top-k).

## TR17: Rückwärts-Matmul per Born-Ziehen (MLP, MNIST und Fashion)
- Vorwärts exakt; im Rückwärtslauf gx und gW nur über s=f·n Terme (f=25 %, 50 %), Schicht 1 und 2. 3 Epochen. Training-Mult. je Beispiel dicht 605.696; gezogen f=25 %: ≈ 358.000 (59 %), f=50 %: ≈ 441.000 (73 %). Kontrollen mit gleichen Mult.: dicht_wenig (weniger Schritte), dicht_klein (schmäler), Top-s (‖G_j‖·‖W_j‖), uniform, je ± Rotation.
- Test-Genauigkeit (Mittel 3 Seeds); Differenz = Idee (bestes Born/optimal nach Val) − stärkste Kontrolle:

| f | Datensatz | dicht voll | dicht_klein | dicht_wenig | Top-s | uniform | Born | optimal | Born+rot | Differenz |
|---|---|---|---|---|---|---|---|---|---|---|
| 25 % | MNIST | 0,979 | 0,980 | 0,976 | 0,979 | 0,960 | 0,968 | 0,976 | 0,959 | −0,004 |
| 25 % | Fashion | 0,875 | 0,873 | 0,864 | 0,855 | 0,839 | 0,846 | 0,858 | 0,840 | −0,015 |
| 50 % | MNIST | 0,979 | 0,980 | 0,977 | 0,979 | – | 0,974 | 0,978 | 0,966 | −0,002 |
| 50 % | Fashion | 0,875 | 0,874 | 0,869 | 0,876 | – | 0,859 | 0,867 | 0,854 | −0,009 |
- Urteil: **rot** (nie über dem kleinen dichten Netz; optimal ≈ gleichauf auf MNIST). Born schlägt uniform klar (+0,9 bis +2 Prozentpunkte bei f=25 %), Rotation schadet auch hier. Kein Byte-LM-Lauf für TR17 (nur MLP; im Bericht offen). Nächster Schritt: keiner; „optimal“ (p~‖δ‖‖W‖) ist die bessere Ziehung als Born, aber ohne Vorteil gegen ein kleineres Netz.

## L15: Cache-Verdrängung nach Born-Gewicht (Byte-LM, KV-Cache)
- Aufbau: d=128, 2 Köpfe, Kontext 128, GELU-FFN, dicht trainiert (val 3,38/3,41/3,21 bpc). Cache-Simulation je Lage und Kopf (Prüfung: ohne Verdrängen identisch zum Modell, Abweichung < 1e-4). Politiken: Fenster, Sink+Fenster, Zufall, H2O (Σα), Born (Σα²); Budget B=16/32/64 Einträge; Ablage fp16, 4 oder 2 Bit ± Rotation. Bytes je Lage und Kopf: B·2·(64·bits/8 + 4 B).
- bpc (Mittel 3 Seeds): ohne Verdrängen fp16 3,287 (32.768 B), 4 Bit 3,290 (9.216 B), 2 Bit 3,345 (5.120 B). B=16 fp16 (4.096 B): Fenster 3,311, Sink 3,308, Zufall 3,308, H2O 3,313, Born 3,313. B=32 2 Bit (1.280 B): 3,355 / 3,357 / 3,354 / 3,358 / 3,360. B=16 2 Bit (640 B): 3,373 / 3,372 / 3,370 / 3,376 / 3,377. Differenz zur besten Kontrolle bei höchstens gleichen Bytes: im Mittel −0,012 / −0,022 / −0,029 (s950/951/952), 0 von 15 Vergleichen über der Schwelle 0,02. Born − H2O: |Differenz| < 0,004 überall.
- Urteil: **gelb**. Born-Verdrängung ist nicht besser als H2O oder ein Fenster, aber der Test ist kaum aussagekräftig: bei Kontext 128 kostet selbst B=16 nur 0,02 bpc, die Politiken unterscheiden sich nicht (auch Zufall gleich). Quantisierung (4 Bit fast verlustfrei, 640–1.280 B) schlägt jede Verdrängung bei gleichen Bytes. Rotation hilft nicht: K/V ohne Ausreißerkanäle (Kurtosis 2,8, 2-Bit-Fehler 0,43 → 0,45). Nächster Schritt: nur mit langem Kontext (≥ 2000) und größerem Modell sinnvoll (Raven/PC); die Idee ist H2O sehr ähnlich.

## TR02: Beispielauswahl nach Born-Wichtigkeit (MLP, MNIST und Fashion)
- m=64 aus 50.000, Gewichte 1/(N·m·p), p = 0,5/N + 0,5·Wichtigkeit (Proxy ‖softmax−onehot‖), 2000 Schritte. „alt“ = Tabelle aus zuletzt gesehenen Beispielen (kein Zusatzaufwand), „pool“ = exakte Bewertung von 3m Beispielen (Zusatzaufwand, Kontrolle uniform mit Batch 2m).
- Test-Genauigkeit (Mittel 3 Seeds): MNIST uniform 0,980, Verlust 0,979, Born alt 0,980, optimal alt 0,979; Pool: uniform_2m 0,981, Verlust 0,981, Born 0,981, optimal 0,981. Fashion: uniform 0,874, Verlust 0,879, Born alt 0,878, optimal alt 0,877; Pool: uniform_2m 0,883, Verlust 0,878, Born 0,879, optimal 0,877. Schritte bis Zielgenauigkeit (Val; MNIST 0,965, Fashion 0,83): MNIST alle 400–900, kein Muster; Fashion uniform 300–400, Born alt 400–500, uniform_2m 200–300.
- Urteil: **gelb**. Differenzen ≤ 0,002 (MNIST), Fashion Born alt +0,4 Prozentpunkte gegen uniform, aber −0,5 Punkte beim gleichen Aufwand gegen uniform_2m. Born (p~w²) und optimal (p~w) nicht unterscheidbar. Lehre: bei diesen leichten Aufgaben ist Wichtigkeitsziehung wirkungslos (Needell/Katharopoulos zeigen Wirkung erst bei schiefer Beispielschwierigkeit). Nächster Schritt: Test mit verrauschten Etiketten oder unbalancierten Klassen, sonst fallen lassen.

## TR01: Gradientenkompression Hadamard + Born-Ziehen (MLP 784-64-10, N=50.890)
- Flacher Gradient, k=2 % oder 10 % von N, SGD mit Momentum, Bytes je Schritt (2 B Wert + 3 B Index je Eintrag + 8 B). Dicht: 101.780 B.
- Test-Genauigkeit, Mittel 3 Seeds (Bytes je Schritt):

| Arm | MNIST 10 % | MNIST 2 % | Fashion 10 % | Fashion 2 % |
|---|---|---|---|---|
| dicht | 0,959 | – | 0,841 | – |
| Top-k + Fehlerrückführung | 0,959 (25.453 B) | 0,958 (5.093 B) | 0,839 | 0,817 |
| uniform | 0,933 | 0,843 | 0,787 | 0,683 |
| uniform + Rotation | 0,950 | 0,929 | 0,830 | 0,814 |
| Born | 0,946 (13.157 B) | 0,929 (3.727 B) | 0,833 | 0,808 (3.117 B) |
| Born + Rotation (Idee) | 0,950 (22.825 B) | 0,929 (4.978 B) | 0,832 | 0,815 |
| QSGD ternär (≈ 250 B) | 0,820 | | 0,735 | |

- Differenz Idee − Top-k+EF: −0,009 / −0,030 (MNIST), −0,007 / −0,002 (Fashion). Gegen die gleichverteilte Kontrolle ohne Rotation klar besser (+1,7 bis +13 Punkte), gegen uniform+Rotation gleichauf (Rotation ist hier der Gewinn, nicht Born). Born ohne Rotation braucht wegen Mehrfachziehungen nur 55–60 % der Bytes bei fast gleicher Güte (MNIST 2 %: 0,929 mit 3.727 B).
- Urteil: **rot** gegen die stärkste Kontrolle (Top-k mit Fehlerrückführung); auf Fashion 2 % praktisch gleichauf. Randwarnung bei vielen Armen (Gitter 0,02–0,2 zu eng bei Rauschen). Lehre: Rotation macht die gleichverteilte Ziehung brauchbar, Born fügt wenig hinzu. Nächster Schritt: Born ohne Rotation mit Fehlerrückführung testen (Bytes-Ersparnis) und Gitter nach unten erweitern, sonst fallen lassen.

## TR13: Kernmenge per Gradienten-Skizze (MLP 784-128-10, Pool 4000)
- Auswahl von 10 % (400) und 30 % (1200) mit Greedy-Facility-Location (CRAIG) auf der 64-dimensionalen Hadamard-Skizze (statt 1290 Zahlen je Beispiel), Training 600 Schritte auf der Auswahl.
- Test-Genauigkeit (Mittel 3 Seeds):

| Datensatz, Anteil | Zufall (5 Ziehungen) | Verlust-Top | Born statisch | Kern voll | Kern Skizze (Idee) | Skizze ungewichtet | ganzer Pool |
|---|---|---|---|---|---|---|---|
| MNIST 10 % | 0,871 | 0,518 | 0,611 | 0,829 | 0,824 | 0,767 | 0,941 |
| MNIST 30 % | 0,916 | 0,923 | 0,796 | 0,936 | 0,934 | 0,934 | 0,941 |
| Fashion 10 % | 0,775 | 0,237 | 0,552 | 0,779 | 0,774 | 0,710 | 0,833 |
| Fashion 30 % | 0,814 | 0,556 | 0,683 | 0,818 | 0,820 | 0,781 | 0,833 |

- Differenz Skizze − stärkste Kontrolle: MNIST 30 % +0,010 (gegen Verlust-Top, +0,018 gegen Zufall); MNIST 10 % −0,047; Fashion 10 % −0,005 (gegen Kern voll), Fashion 30 % +0,002. Skizze ≈ volle Gradienten (−0,000 bis −0,005): die Skizze verliert fast nichts.
- Urteil: **gelb**. Nur MNIST 30 % klar besser als Zufall, bei 10 % verliert die Kernmenge (Gewichte bis 50 verzerren, 400 Beispiele zu wenig). Auswahlkosten (Greedy n²·r) nicht in den Trainings-FLOPs, bei Pool 4000 etwa 45 s. Lehre: Die Skizze genügt; der Gewinn der Kernmenge ist klein und von der Datenmenge abhängig. Nächster Schritt: bei größerem Pool mit Neuauswahl während des Trainings, sonst fallen lassen.

## Zählungen (Pflichtfelder)
Parameter, Bytes, Mult./Add. und Zeiten stehen in den Rohdaten je Zelle (`param`, `mult_*`, `add_*`, `bytes_*`, `sekunden`). Matmul-FLOPs entsprechen den gezählten Multiplikationen (Simulation mit dichter Matrix und Nullen; gezählt wird die dünne Rechnung). Messzeiten der Simulation sind nicht aussagekräftig. Alle Rechnungen: 2 Threads, Tuning-Seeds 950–952, kein Mess-Seed.
