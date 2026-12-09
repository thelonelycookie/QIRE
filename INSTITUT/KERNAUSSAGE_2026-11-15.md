# Kernaussage für die Jugend-forscht-Arbeit (Stand 15.11.2026)

*Statuszeilen in §4 am 09.12.2026 nachgezogen (I-050, I-051, I-043-1B, I-053), sonst Stand 15.11.2026. Ersetzt `KERNAUSSAGE_2026-10-07.md`. Grundlage: `JUGEND_FORSCHT/arbeit/befunde.md` §6 und §7 (Stand 14.11.2026), `LABORBUCH.md`, `ergebnisse/*.json`. Keine Zahl ist neu gerechnet; Zahlen stehen mit Quelle in `befunde.md` §3. Literaturangaben teils nur aus Suchauszügen (siehe `JUGEND_FORSCHT/arbeit/neuheit_volltext.md`).*

## 1. Kernaussage in 3 Sätzen
1. Eine feste, billige Mischung (Hadamard/Fastfood, O(N log N), 0 gelernte Mischparameter) mit quadratischer Auslese ersetzt die gelernte QIRE-Zelle ohne messbaren Verlust und auf Fashion-MNIST sogar eine 16,8-Mio-Parameter-Schicht. Das ist ein **quanten-inspirierter Vorteil bei Parametern und Speicher, kein Quantenvorteil**: Die Wirkung ist klassisch erklärbar (I-038).
2. Der Vorteil kommt aus Struktur (Mischung plus Gruppierung), nicht aus dem Born-Quadrat, und gilt nur hinter guten Merkmalen (Fashion, CNN-Kopf bei vollem Training), nicht auf Rohpixeln von CIFAR-10. Im Sprachmodell ist die Struktur kompakter, aber bei gleichen Matmul-FLOPs nicht besser; der frühere Befund „Sz schlägt dicht“ war ein Frühregime-Effekt (I-045-v3 bis v5, I-047, I-049).
3. Strukturierte Mischungen und |·|² sind bekannt (Fastfood, SORF, OPU-Merkmale); der Beitrag ist ein kontrollierter, vorregistrierter Vergleich mit Negativ- und Positivkontrollen, ehrlich dokumentierten Negativbefunden und der Messung, was Mischung an Information pro Schuss kostet (I-040-v2, I-046, I-046-v2). Nicht behauptet: „erstmals“, „neue Architektur“, „Born schlägt klassische Nichtlinearitäten“.

## 2. Belegtabelle (IDs nach `befunde.md` §6)
| Nr | Aussage | Läufe | Kernzahl | Stärke |
|---|---|---|---|---|
| 1 | Gelernte QIRE-Zelle ≡ feste dichte Mischung (Haar) ≡ Fastfood-2; gelernte Winkel tragen nichts | I-038 H-A/H-B/H-C; I-041 H4; I-005-v2 V-1 | TOST ±0,5 pp: +0,18 / +0,10 pp (H-A), +0,22 / +0,07 (H-B), +0,09 / +0,01 (H-C); 20 Seeds | belegt (gleichwertig) |
| 2 | Vorsprung gegen Pixelmodelle aus Mischung plus Nichtlinearität, wächst auf MNIST mit Größe, nicht spezifisch Born | I-038 H-D/H-E/H-G; I-039-v2; I-041 H1–H3; I-042 H2 | H-D +2,84 / +1,43 pp; H-E +2,21 / +1,27 pp; gegen beste klassische Nichtlinearität nur +0,35 pp (MNIST), 0,00 (Fashion); bei gleichem Bitbudget gleichwertig (−0,39 pp) | belegt; Born-Teil nur Hinweis |
| 3 | 110 reelle Parameter genügen für ≥ 70 % MNIST 16×16; Gewinn gegen klassisch kommt aus Struktur | I-039 H1/H2; I-039-v2 | 80,46 ± 0,81 % (882 formale / 3.046 strenge Strukturbits); 20 Seeds | belegt, mit Bitvorbehalt |
| 4 | Feste Struktur ersetzt 16,8-Mio-Schicht auf Fashion ohne Verlust; schneller ab N ≥ 4.096; versagt auf CIFAR-Rohpixeln | I-042, I-042-r; I-044 H1/H2 | Fashion +0,23 / +0,26 pp (15 Seeds); Zeit 3,6–19× (Fashion), 7–54× (CIFAR); CIFAR −6,33 pp, 3 Strukturschichten −5,63 pp | belegt (CPU, 1 Thread) |
| 5 | Strukturkopf im CNN hält bei vollem Training | I-044-r H3; I-044-v3; I-044-v4 | +0,96 pp gegen linearen Kopf bei 48 Epochen (n = 10, Seeds 2710–2719), ≈ 85× weniger Kopfparameter als dichter Kopf; früherer Vorsprung teils Budgeteffekt (v3 H0, v4 korrigiert) | belegt (ein Datensatz, keine Replikation) |
| 6 | Byte-LM: Fastfood + z² kompakter, bei gleichen Matmul-FLOPs nicht besser; bei ideal gleichen Operationen vorn; z² schlägt GELU im Tensornetz | I-045-v2 bis v5; I-047; I-049 | v5: +0,078 / +0,108 bpc (Di_z2 − Sz); v4: Df_z2 −0,081 bpc besser; I-047 H3 +0,040 bpc; Sz 43 k gegen 2,38 M FFN-Parameter | belegt, mit Vorbehalt (Zeit: Torch-FWHT bei Batch 1 6,7–8× langsamer) |
| 7 | Dichte Mischung verbessert exakte Auslese, verschlechtert Information pro Schuss; gelernter Kompromiss nur mit vielen Parametern | I-040-v2 H1/H4; I-046 H1; I-046-v2 H1–H3 | Haar +3,5 pp, −0,20 Bit/Schuss; I-046: λ = 0,25 holt 0,568 von 0,614 Bit für −1,1 pp mit 32.640 Parametern; bei 384 Parametern H0 | belegt; Neuheit offen |
| 8 | Chatbot-Adapter: Gewinn wächst nur schwach mit Lagen, LoRA bleibt vorn | T-006 K1–K3 (Projekttagebuch 07.10.) | b = 0,081 [0,078; 0,084]; qire_L40 − lora_r1 = +0,1045 nats (0/8 Seeds besser); Anteil am LoRA-Gewinn 55 / 57 / 62 % (L10/20/40) | belegt (ein Modell, ein Datensatz; `qire_L10_600` 1/8) |
| 9 | Magie-/Clifford-Linie: Ressourcenaussage T-Gatter, kein Quantennutzen | I-034, I-034-fashion, C-mnist, C-fashion, I-005-v2 | 2,25 % der Hardware-T auf MNIST; Fashion repliziert nicht (12,44 %, H0) | Hinweis (Kap. 11, Absatz) |
| 10 | Satz „Rang 2h ⇒ flaches Walsh-Spektrum“; Adapter-Algebra so(256) | v2/09; v5 (Erkundung) | Beweis bzw. Rechnung, kein Lauf | belegt (math.) / Hinweis |

## 3. Nicht belegt oder widerlegt
- **Quantenvorteil / Quanteneffekt der Zelle:** nicht belegt (I-038); Kern ist dequantisiert (v6, Erkundung).
- **Born-Quadrat als generell bessere Nichtlinearität:** nicht belegt (I-038 H-G, I-039-v2, I-041 H3, I-042 H2).
- **I-039-Vorsprung (+5,61 pp) als Born-Effekt:** widerlegt (I-039-v2); er ist Struktur.
- **Struktur auf CIFAR-Rohpixeln, auch mit mehr Schichten:** widerlegt (I-042-r H1, I-044 H1/H2).
- **Fastfood spart Rechenzeit im Sprachmodell bei gleichen Matmul-FLOPs:** nicht belegt (I-045-v4); „Sz schlägt dicht“ war Frühregime-Effekt (I-045-v3, I-049 H2).
- **Tensor-Train, Hourglass+LRU, Hadamard-Kompression schlagen die klassische Referenz:** nicht belegt (I-047 H1/H2, I-049 H1, I-048 H1).
- **Strukturierte Messbasis dominiert bei 384 Parametern:** nicht belegt (I-046-v2).
- **η = I/χ sagt den Schussbedarf voraus:** nicht belegt (I-040-v2 H3).
- **Clifford-Suche besser als Haar²:** nicht belegt (I-038 H-F).
- **Echter Zeitgewinn auf CPU unter N ≈ 1–2k:** nein (I-041).
- **Ältere Hinweise zurückgenommen:** C-skala v1 (durch v2), C-clifford v1 (Design-Artefakt), I-044-v3-Fazit (durch v4), I-045-v2-Ausnahmehinweis (durch v3–v5).
- **Offenlegungen:** I-039-Rauchtest einmal auf Mess-Seed 2020; I-038-Suche nur gepaart auf 10 Seeds; Bilder 16×16 bzw. resampeltes 32×32; I-015-hybrid und I-024 teilen MNIST-Seeds 100–109; T-006 Lernrate L20/L40 am untersten Gitterwert.

## 4. Offene Punkte
| Punkt | Stand | Wirkung auf die Aussage |
|---|---|---|
| **I-050, I-051** (Raven: Clifford-Orbit-Codebuch gegen E8; byte-faire Rate-Güte-Reihe) | **erledigt, Ergebnis im Repo** (LABORBUCH 03.11.2026, `ergebnisse/I-050`, `I-051`). I-050 H1: Gleichwertigkeit nicht nachgewiesen, A − B −0,0195 bpc, zweiseitig p = 0,08, von einer Einheit getragen; Gewinn aus der 8D-Packung. I-051: H1 abgelehnt (Rotation hilft bei 2 bpw, 0,20–0,87 bpc), H2 nicht gesichert (n = 5, p_Holm 0,094), H3 NEIN; kleineres 4-Bit-Modell gewinnt bei 2 bpw ab T = 4000 | als Befund zitierbar, mit den Vorbehalten aus `befunde.md` §3.2 |
| **I-043-1B** (Fastfood-Adapter auf LLäMmlein-1B gegen LoRA) | **erledigt, Ergebnis im Repo** (LABORBUCH 16.11.2026, 12,6 GPU-Stunden, n = 5): H1 H0 (LoRA r = 4 besser um 0,0022 nats), H2 BORN_TRAEGT (+0,0025 nats) | Aussage 6 überträgt sich nicht auf Adapter bei gleicher Parameterzahl; Effekte winzig |
| **I-053** (Replikation Strukturkopf: CIFAR-100, SVHN, 96 Epochen) | vorregistriert 02.12.2026, läuft auf Raven (Agenda `offen`), kein Ergebnis im Repo | entscheidet, ob Aussage 5 repliziert (siehe `RUECKSCHAU_2026-12-08.md` §4) |
| T-006 `qire_L10_600` | 1/8 Seeds | Budget- gegen Strukturgrenze offen |
| T-ternaer-mehr | `wartet`, Modul nicht gebaut | Pareto-Befund cliff0 bleibt n = 10 |
| Neuheitsprüfung per Volltext, fairer Bitvergleich auf weiteren Aufgaben | siehe `neuheit_volltext.md` | Formulierung „kein erstmals“ bleibt |
| MPI-Skalierung (≥ 1 Mrd. Parameter) | Zugang in Aussicht | Ausblick |
| Neue vorregistrierte Läufe | nur mit Maltes Freigabe | – |

## 5. Titel und Gliederung
Titelvarianten und 11-Punkte-Gliederung unverändert aus `KERNAUSSAGE_2026-10-07.md` §5; die Kapitelzuordnung der Läufe steht aktuell in `JUGEND_FORSCHT/GLIEDERUNG.md` §4. Titelwahl und Fachgebiet: Malte (`JUGEND_FORSCHT/arbeit/anmeldung.md`).
