# I-051 Auswertung (automatisch, 03.11.2026 14:53)

Einheiten fertig: 20/20. Test-bpc bei Zielbytes (2/3/4 bpw + fp16-Rest).

| Ziel | T | bester Arm (bpc) | gesichert schlechter | gleichwertig (TOST ±0,02) |
|---|---|---|---|---|
| z2 | T2000 | had_e8 (3.1004) | g16s16 +0.766, g16s8 +0.395, g32s16 +0.425, g32s8 +0.247, had_lloyd +0.042, msb +0.258 |  |
| z2 | T4000 | mittel_q4 (2.5904) | g16s16 +1.949, g16s8 +1.028, g32s16 +1.110, g32s8 +0.682, lloyd_row +0.388, msb +0.581 |  |
| z2 | T8000 | mittel_q4 (2.3542) | g16s16 +2.599, g16s8 +1.420, g32s16 +1.507, g32s8 +0.971, had_e8 +0.244, had_lloyd +0.455, lloyd_row +0.612, msb +0.798 |  |
| z2 | T16000 | mittel_q4 (2.2515) | g16s16 +3.411, g16s8 +1.956, g32s16 +2.077, g32s8 +1.429, had_e8 +0.451, had_lloyd +0.770, lloyd_row +1.042, msb +1.317 |  |
| z3 | T2000 | mittel_q4 (2.9628) | mittel_fp16 +0.180 |  |
| z3 | T4000 | mittel_q4 (2.4764) | g16s16 +0.357 |  |
| z3 | T8000 | mittel_q4 (2.2669) | g16s16 +0.499, g16s8 +0.268, g32s16 +0.314, g32s8 +0.201, had_lloyd +0.081, lloyd_row +0.160, mittel_fp16 +0.136, msb +0.379 |  |
| z3 | T16000 | mittel_q4 (2.1956) | g16s16 +0.770, g16s8 +0.400, g32s16 +0.479, g32s8 +0.291, gptq_had_g32s8 +0.035, had_e8 +0.048, had_lloyd +0.113, lloyd_row +0.214, mittel_fp16 +0.090, msb +0.507 |  |
| z4 | T2000 | mittel_q4 (2.8598) |  |  |
| z4 | T4000 | mittel_q4 (2.4310) | mittel_fp16 +0.219 |  |
| z4 | T8000 | gptq_had_g32s8 (2.2194) | g16s16 +0.112, had_lloyd +0.019, lloyd_row +0.041, mittel_fp16 +0.136 |  |
| z4 | T16000 | gptq_had_g32s8 (2.1160) | g16s16 +0.151, had_lloyd +0.023, mittel_fp16 +0.082, mittel_q4 +0.041 |  |

**H1:** ABGELEHNT: had_lloyd<g32s8@T2000, had_e8<g32s8@T2000, had_lloyd<msb@T4000, had_e8<msb@T4000, had_lloyd<msb@T8000, had_e8<msb@T8000, had_lloyd<msb@T16000, had_e8<msb@T16000. had_lloyd<g32s8@T2000 -0.2048 (p_Holm 0.00211); had_e8<g32s8@T2000 -0.2472 (p_Holm 0.000716); had_lloyd<msb@T4000 -0.3433 (p_Holm 0.00499); had_e8<msb@T4000 -0.4442 (p_Holm 0.00412); had_lloyd<msb@T8000 -0.3424 (p_Holm 0.00323); had_e8<msb@T8000 -0.5535 (p_Holm 0.000857); had_lloyd<msb@T16000 -0.5472 (p_Holm 0.00211); had_e8<msb@T16000 -0.8665 (p_Holm 0.000321)
**H2:** z2: nicht gesichert (5/5 Steigungen < 0); z3: nicht gesichert (2/5 Steigungen < 0); z4: nicht gesichert (1/5 Steigungen < 0). z2: Differenz Mittel−PTQ je T 2000 +0.042, 4000 -0.137, 8000 -0.244, 16000 -0.451; z3: Differenz Mittel−PTQ je T 2000 -0.049, 4000 -0.036, 8000 -0.030, 16000 -0.035; z4: Differenz Mittel−PTQ je T 2000 -0.136, 4000 -0.038, 8000 +0.010, 16000 +0.041
**H3:** NEIN, Rangfolgen stimmen ueberein (rho >= 0,8); rho je T 2000 0.84, 4000 0.94, 8000 0.90, 16000 0.76, Mittel 0.86

- A8 Orbit-8D nur als Anschluss an I-050 (andere Seeds), nicht in den gepaarten Tests.
- A9 MSB ohne lokale Suche (WGM-LO), sonst nach Volltext; A6 GPTQ-artig mit Eingaben aus dem fp-Modell (nicht sequentiell).
- Interpolation linear in log-Bytes, Randextrapolation hoechstens 5 % der Bytes; A10 gilt direkt fuer seinen Zielpunkt (Bytes <= Ziel).
- H1: Rotationsarme A2, A7 gegen den besten rotationsfreien Arm (A3, A4, A6 ohne Hadamard, A9), einseitig, Holm ueber 2 Arme x 4 T.
- H2: Mittelmodell = besseres von fp16/4 Bit je Zielpunkt und T (Mittel ueber Seeds); Vorzeichentest der Steigung je Seed, Holm ueber 3 Zielpunkte.
- H3: Spearman zwischen Rang nach Test-bpc und nach Wortanteil bei 2 bpw je T (Seed-Mittel); Urteil am Mittel der vier rho.
- Wirkung klassisch (I-038): quanten-inspiriert.
