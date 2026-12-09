# Verbesserungen im Code (09.12.2026)

Grundlage: ENTSCHEIDUNGEN_2026-12-09 (Punkt 4 und 7), METHODIK.md, RUECKSCHAU_2026-12-08 §3.
**Nichts vorregistriert, nichts gerechnet, kein Eintrag in agenda.json oder LABORBUCH, nicht committet.** Geprüft wurde nur mit Unit-Tests und
Importprüfungen auf synthetischen Daten (keine Mess- und keine Tuning-Seeds eines Laufs).

Testlauf am Ende: `python3 -m pytest tests --deselect tests/test_vortests.py` → 80 bestanden. Zusätzlich
`pytest tests/test_vortests.py -k kompression_bytes` → bestanden. `werkzeuge/fehlerbuch_lint.py --streng` meldet für die neuen Module nichts.
(Für `gesamt_kombi` wird `qiskit` gebraucht; im Container nachinstalliert.)

## Gemeinsame Bausteine (neu)
`INSTITUT/labor/methodik_next.py`: Lernratengitter nach beiden Seiten (`lr_gitter`), eine Suche je Zelle mit automatischer Verlängerung
(`lr_suche_je_zelle`), `rand_warnung`, `warnungen_aus_tuning`, `urteil_mit_warnung` (hängt „VORBEHALT“ an ein Urteil), Pflichtzählung
(`zaehlung`/`pruefe_zaehlung`: Parameter, Bytes inkl. Skalen, ideale Ops, Matmul-FLOPs, Zeit), `zeitreihe_pruefen` (≥ 3 Punkte),
`pruefe_familie` (≥ 2 Datensätze), `kontrollen_zuerst`, `differenz` (immer A − B, positiv = besser), `stoppuhr` mit wählbarer Threadzahl.
Test: `tests/test_methodik_next.py`.

Alle `_v_next`-Module importieren das Original und lassen es unverändert. Jedes hat `plan()` (beschreibt den Lauf, rechnet nichts) und `zaehle()`.

## I-048 (Fehlerkorrektur im Original)
- **Schwäche:** `quant_rows(W, bits=2)` erzeugte nur `2^bits − 1 = 3` Stufen (ternär {−1, 0, 1}·s), obwohl 2 Bit je Gewicht gezählt werden. Die Quantisierungsarme waren gegen ihr Bytebudget benachteiligt.
- **Änderung:** `INSTITUT/abteilungen/kompression_bytes.py::quant_rows(W, bits, alt=False)`. Neu: Mittelpunkt-Raster {±0,5; ±1,5; …}·s mit `2^bits` Stufen (2 Bit: {−1,5; −0,5; 0,5; 1,5}·s), Zeilenskala weiter per MSE-Gitter. `alt=True` reproduziert das alte Verhalten (nur zum Nachrechnen früherer Läufe). Der Vortest in derselben Datei prüft jetzt „höchstens 2^b Stufen“ und „2 Bit: genau 4 Stufen“.
- **Wirkung auf 3/4 Bit:** gilt für alle Bitzahlen (3 Bit: 8 statt 7 Stufen, 4 Bit: 16 statt 15).
- **Benutzt von:** `QLinear` in kompression_bytes selbst (I-048), `erkundung/K03.py`, `K05.py`, `K06.py`, `e_basis.py` (`quant_g`). Eigene, unveränderte Kopien haben `recherche/2026-10-27_welle/w4/w4_hadamard_quant.py` und `r1`.
  - K03: der Arm `skalar2` ist als „ternär“ ausdrücklich ein Vergleichsarm neben `skalar4`; er ruft deshalb jetzt `alt=True` auf (Bedeutung bleibt wie dokumentiert).
  - K05, K06, e_basis: laufen künftig mit 4 Stufen. Frühere Erkundungszahlen dieser Skripte sind damit nur mit `alt=True` nachrechenbar. Nicht angepasst, weil Erkundung ohne Befund.
- **Dateien:** geändert `INSTITUT/abteilungen/kompression_bytes.py`, `INSTITUT/erkundung/K03.py`; neu `tests/test_quant_rows.py` (6 Tests: genau 4 Stufen je Zeile, Raster, Stufen ≤ 2^b und Fehler sinkt mit Bits, 4 Stufen besser als ternär, Altverhalten, Nullzeile).
- **Test:** 6/6 bestanden; Vortest kompression_bytes bestanden.
- **Offen:** I-048 muss erst nach Maltes Freigabe (Entscheidung 7) wiederholt werden; I-050/I-051 benutzen eigene Quantisierer und sind hier nicht angefasst.

## I-034-fashion → `abteilungen/gesamt_kombi_v_next.py`
- **Schwäche:** Top-m (48/32), Stufen (0, 2, 8) und Rate 0,08 sind MNIST-kalibriert; Fashion verlor mehr; eine Rate für alle; nur ein Datensatz.
- **Änderung:** Kalibrierung je Datensatz auf einem Tuning-Seed (`kalibriere`): m-Gitter 16…128, Stufengitter aus `K.T_JE_K`, Auswahlregeln `waehle_m` / `waehle_stufe` (kleinstes m bzw. k innerhalb 0,5 pp, mit Randwarnung), Rate je Zelle beidseitig (`lr_je_zelle`). Stärkste Kontrollen zuerst: Zufalls-m gegen Top-m, k0 klassisch. Datensätze fashion_mnist UND mnist von Anfang an. `baue_konfig` erzeugt STUFENMODELLE/VARIANTEN/FESTE/HAUPT mit freien m, k. Zählung `zaehle`.
- **Grenze (ehrlich):** `gesamt_kombi.py` hat die Namen `kombi_m48`, `top_48` usw. fest im Code (seed_zeile, auswertung, urteil, Vortest). Der eigentliche Messlauf mit anderen m braucht eine Verallgemeinerung dieser Funktionen; sie ist NICHT Teil dieses Entwurfs. Fertig sind Kalibrierung, Auswahlregeln und Konfigurationsbau.
- **Test:** Auswahlregeln, Randwarnungen, Konfig-Konsistenz (alle Stufen in `T_JE_K`, alle Namen aufgelöst), Zählung: bestanden. `kalibriere` selbst wurde nicht ausgeführt (würde trainieren).

## I-041 → `abteilungen/skalierung_n10_v_next.py`
- **Schwäche:** 32×32 bei MNIST/Fashion nur bilinear hochgerechnet; Zeit nur 1 Thread und nur numpy; Randwahl von L2 vermerkt, aber nicht im Urteil; keine Kontrolle mit kleinem dichtem Modell; 2 Datensätze.
- **Änderung:** echter 32×32-Datensatz `cifar10_grau` (Luminanz; 16×16 per Flächenmittel daraus) als dritter Datensatz; Zeit mit 1/2/4 Threads (dichte Matmul gegen FWHT in torch, `fwht_torch`); L2 je Zelle beidseitig (Faktor 10^0,5) mit Randwarnung; Kontrollen zuerst: `haar_klein_sq` (dichte Haar-Mischung mit d/16 Zeilen), `pix`; Zählungen.
- **Ehrliche Einschränkung:** Gleiche Bytes wie Fastfood (d/4 Byte) sind für eine dichte Mischung unmöglich (eine fp32-Zeile kostet schon 16×mehr). `haar_klein_sq` weist seine echten Bytes aus. Ein echter kompilierter FWHT-Kernel fehlt weiter; die Zeitaussage gilt nur für numpy/torch-Implementierungen.
- **Test:** Plan, Zählungen, FWHT-torch = dichte Walsh-Matrix, Zeitmessung (kleines N): bestanden. Das Laden der CIFAR-Daten wurde nicht getestet (Daten liegen im Container nicht).

## I-042 / I-042-r → `abteilungen/struktur_gross_v_next.py`
- **Schwäche:** 5 Epochen, keine Augmentierung, Tuning auf 1 Seed, I-042-r übernimmt feste Raten; kein linearer Arm, keine Zufalls-Orthogonale, kein kleines dichtes Modell gleicher Bytes.
- **Änderung:** Zeitreihe Epochen (5, 15, 40); Rate je Zelle (Datensatz, N, Arm, Epochen) beidseitig mit Randwarnung (`tuning_je_zelle`, `urteil_zusatz`); dritter Datensatz svhn (neben cifar10, fashion32); Kontrollen zuerst: `LIN` (linear), `Q` (feste Zufalls-Orthogonale + z²), `Akl` (dichtes Netz mit den Gesamt-Bytes von E); Augmentierung (Spiegel + Verschiebung, nur Training); Zählungen und Zeit mit mehreren Threads (`zeit_next`).
- **Test:** Plan (189 Zellen), Pflichtzählung für alle Arme, Vorwärtslauf aller Arme, Orthogonalität, Augmentierungsform: bestanden. Training nicht ausgeführt.

## I-044-r → `abteilungen/struktur_tief_v_next.py`
- **Schwäche:** 4 Epochen, keine Augmentierung, feste Rate 3e-3 aus einem Tuning-Seed, nur CIFAR-10, keine starke Kontrolle.
- **Änderung:** Epochen (4, 12, 30), Rate je Zelle (Datensatz, Arm, Epochen) mit Randwarnung; Datensätze cifar10 und svhn; Kontrollen zuerst: `Klin` (CNN-Merkmale + linearer Kopf), `Kq` (feste Zufalls-Orthogonale statt Fastfood), `Kdk` (dichter Kopf mit höchstens den Bytes von Ks, Breite 47); Augmentierung; Zählungen inkl. Conv-FLOPs; Zeit mit Threads.
- **Test:** Plan (42 Zellen), Zählungen, Vorwärtslauf aller 7 Arme: bestanden.

## I-046 / I-046-v2 → `abteilungen/pareto_schuss_v_next.py`
- **Schwäche:** nur zwei Budgetpunkte (32.640 gegen 384), nur MNIST, keine Kontrolle mit gleichen Parametern ohne Struktur.
- **Änderung:** Lagen (3, 16, 32, 64) → 384 / 2.048 / 4.096 / 8.192 Winkel (`trainiere_klein_next` mit freier Lagenzahl); Datensätze mnist und fashion_mnist; Rate je Zelle (Datensatz, Typ, Lagen, λ) beidseitig; Kontrollen zuerst: `lin` (linearer Kopf auf Pixeln), `haar`, `blk` (dichte gelernte Orthogonale nur auf b Koordinaten mit b(b−1)/2 ≤ Budget); Zählungen (Hadamard als FWHT bzw. dichte Matrix getrennt).
- **Test:** Budgets, Blockgröße, Zählungen, Orthogonalität von ff/gi/blk nach 2 Schritten auf Zufallsdaten: bestanden.

## Allgemeiner Hinweis für die Vorregistrierung
- Seeds, Hypothesen, Urteilslogik und Tuning-Seeds sind in den `_v_next`-Modulen bewusst NICHT festgelegt; das macht die spätere Vorregistrierung. Tuning-Seeds müssen frisch sein (nicht in `_BELEGT`).
- Zählung und Zeit sind Pflichtfelder (`pruefe_zaehlung`); die Zeitfelder werden erst mit `zeit_next` gefüllt.
- Nicht verbessert (nicht im Auftrag): I-050, I-051, I-043-1B, T-006, I-045, I-049.
