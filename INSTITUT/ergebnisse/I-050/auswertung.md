# I-050 Auswertung (automatisch, 03.11.2026 10:45)

Einheiten fertig: 10/10 (Seeds 3000-3004 x T 4000/8000). Test-bpc.

| Arm | 2 bpw: Test-bpc ± sd | bpw | SNR dB | 3 bpw: Test-bpc ± sd | bpw | SNR dB |
|---|---|---|---|---|---|---|
| A | 2.6030 ± 0.0546 | 2.109 | 10.61 | 2.3886 ± 0.1175 | 3.104 | 15.87 |
| B | 2.6225 ± 0.0773 | 2.098 | 10.49 | 2.3877 ± 0.1186 | 3.098 | 15.93 |
| C | 2.7533 ± 0.0644 | 2.100 | 9.35 | 2.4114 ± 0.1148 | 3.101 | 14.68 |
| D | 2.8843 ± 0.1229 | 2.095 | 9.14 | 2.4540 ± 0.1068 | 3.096 | 14.39 |
| E | 3.2557 ± 0.2097 | 2.102 | 7.45 | 2.4970 ± 0.1003 | 3.169 | 12.75 |

**H1 (TOST A−B, 2 bpw, Grenze 0,02):** nicht gleichwertig nachgewiesen; A besser (Orbit besser als E8); A−B -0.0195 bpc, 90-%-KI [-0.0377; -0.0013], p_TOST 0.48, n 10.
**H2 2 bpw (vorregistriert):** alle 6 Holm-signifikant: A<C -0.1503 (10/10, p_Holm 4.66e-05); A<D -0.2813 (10/10, p_Holm 4.07e-05); A<E -0.6527 (10/10, p_Holm 1.03e-05); B<C -0.1308 (10/10, p_Holm 9.34e-05); B<D -0.2618 (10/10, p_Holm 4.07e-05); B<E -0.6332 (10/10, p_Holm 9.67e-06)
**H3 2 bpw (C−D):** -0.1310 bpc, 90-%-KI [-0.1799; -0.0822].
**H2 3 bpw (beschreibend):** alle 6 Holm-signifikant: A<C -0.0227 (10/10, p_Holm 4.34e-05); A<D -0.0653 (10/10, p_Holm 8.43e-05); A<E -0.1083 (10/10, p_Holm 1.39e-05); B<C -0.0237 (10/10, p_Holm 8.43e-05); B<D -0.0663 (10/10, p_Holm 8.43e-05); B<E -0.1093 (10/10, p_Holm 1.39e-05)
**H3 3 bpw (C−D):** -0.0426 bpc, 90-%-KI [-0.0584; -0.0268].

Bytegleichheit: max. Abweichung 2 bpw 0.4 %, 3 bpw 1.8 %.

- Rate 3 bpw: Arm A = Orbit-4D statt Orbit-8D (2^24 Punkte nicht in 2 h je Seed kodierbar), vorab erlaubt.
- E8 ist ein Nachbau mit Heuristik-Kodierer, nicht E8P (QuIP#).
- H2 wird bei 2 bpw (wie H1) als Holm-Familie geprueft; 3 bpw beschreibend.
- Wirkung klassisch (I-038): quanten-inspiriert.
