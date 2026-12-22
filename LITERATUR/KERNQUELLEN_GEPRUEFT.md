# Kernquellen geprüft (22.12.2026)

## Verfahren
- Metadaten gegen arXiv-API, Crossref, PMLR, ACL Anthology, NeurIPS-Seiten bzw. Websuche.
- Aussagen gegen den Text der arXiv-PDFs, **gezielt per Stichwortsuche in den betreffenden Abschnitten**, nicht als Volltextlektüre. Die Lesestatus in `literatur.bib` bleiben deshalb „Auszug“ oder wie bisher; vor der Abgabe die zitierten Stellen selbst lesen.
- Status: **ok** = bestätigt, **ungenau** = siehe Korrekturliste, **offen** = keine Quelle bzw. nicht geprüft.

## Tabelle
| Quelle (BibTeX-Schlüssel) | Venue, arXiv/DOI | Aussage, für die wir zitieren | Status |
|---|---|---|---|
| Le, Sarlós, Smola: Fastfood (`le2013fastfood`) | ICML 2013, PMLR 28(3):244–252; 1408.3060 | 100× schneller, 1000× weniger Speicher | ok; Titel und O-Angabe ungenau (K3, K4) |
| Ashkboos u. a.: QuaRot (`quarot2024`) | NeurIPS 2024; 2404.00456 | Rotation entfernt Ausreißer, 4 Bit W/A/KV | ok |
| Chee u. a.: QuIP (`chee2023quip`) | NeurIPS 2023; 2307.13304 | Inkohärenz durch Zufallsrotation | ok |
| Tseng u. a.: QuIP# (`tseng2024quipsharp`) | ICML 2024, PMLR 235; 2402.04396 | RHT + E8, 2 Bit nutzbar; 7B: 6,19 / ohne Feintuning 8,22 / ohne E8 11,2 | ok; „2 Bit nur mit Feintuning“ ungenau (K1) |
| Liu u. a.: SpinQuant (`spinquant2024`) | ICLR 2025; 2405.16406 | gelernte Rotation, bis +16,2 Punkte gegen Zufallsrotation | ok |
| Frantar u. a.: GPTQ (`frantar2023gptq`) | ICLR 2023; 2210.17323 | Rundung mit Hesse-Näherung | ok |
| Xiao u. a.: SmoothQuant (`xiao2023smoothquant`) | ICML 2023, PMLR 202:38087–38099; 2211.10438 | für W8A8 entworfen | ok |
| Dettmers u. a.: LLM.int8 (`dettmers2022llmint8`) | NeurIPS 2022; 2208.07339 | Ausreißer ab etwa 6,7 Mrd. | ok, mit Einschränkung (K6) |
| Liu u. a.: KIVI (`liu2024kivi`) | ICML 2024, PMLR 235:32332–32344; 2402.02750 | Keys pro Kanal, Values pro Token | ok; „KV-Rotation hilft (KIVI)“ ungenau (K5) |
| Zhang u. a.: H2O (`zhang2023h2o`) | NeurIPS 2023; 2306.14048 | Aufmerksamkeitssummen schief, lange Kontexte | ok |
| Tang (`tang2019`) | STOC 2019, 217–228; 1807.04271 | sublinear bei niedrigem Rang | ungenau (K2) |
| Drineas, Kannan, Mahoney (`drineas2006matrixmult`) | SIAM J. Comput. 36(1):132–157; doi:10.1137/S0097539704442684 | p ∝ ‖A‖·‖B‖ optimal, Fehlerschranke | ok (Metadaten geprüft; Satz nicht am Original gelesen) |
| Needell, Srebro, Ward (`needell2016sgd`) | Math. Program. 155:549–573 (2016), NeurIPS 2014; 1310.5715 | p ∝ ‖g‖ varianzoptimal | **ungenau** (K7); Mischung mit Gleichverteilung: ok |
| Zhao, Zhang (`zhao2015importance`) | ICML 2015, PMLR 37:1–9; 1401.2753 | p ∝ Gradientennorm varianzminimal | ok (Metadaten; die richtige Quelle für K7) |
| Leviathan u. a. (`leviathan2023speculative`) | ICML 2023, PMLR 202:19274–19286; 2211.17192 | Verteilung bleibt exakt; 2–3× | ok; Übertragung auf Pi ungenau (K8) |
| Molchanov u. a. 2017 (`molchanov2017pruning`) | ICLR 2017; 1611.06440 | Taylor-Kriterium Aktivierung × Gradient | ok |
| Molchanov u. a. 2019 (`molchanov2019importance`) | CVPR 2019, 11256–11264; 1906.10771 | Taylor-Wichtigkeit | ok |
| Sun u. a.: Wanda (`sun2024wanda`) | ICLR 2024; 2306.11695 | |w|·‖x‖, ohne Nachtraining | ok |
| Teerapittayanon u. a.: BranchyNet (`teerapittayanon2016branchynet`) | ICPR 2016, 2464–2469; 1709.01686 | Frühausstieg | ok |
| Panahi u. a.: word2ket (`panahi2020word2ket`) | ICLR 2020; 1911.04975 | Tensorprodukt-Einbettung | ok |
| Blalock u. a. (`blalock2020pruning`) | MLSys 2020; 2003.03033 | 81 Arbeiten, mehrere Betriebspunkte/Paare | ok |
| Dehghani u. a. (`dehghani2022misnomer`) | ICLR 2022; 2110.12894 | Kostenmaße widersprechen sich | ok (Jahr 2022 statt 2021 zitieren) |
| Melis u. a. (`melis2018evaluation`) | ICLR 2018; 1707.05589 | Tuning-Parität, ca. 1500 Versuche | ok |
| Lucic u. a. (`lucic2018gans`) | NeurIPS 2018; 1711.10337 | gleiches Suchbudget | ok |
| Ferrari Dacrema u. a. (`dacrema2019progress`) | RecSys 2019; 1907.06902 | 18 Verfahren, 7 reproduzierbar, 6 geschlagen | ok |
| Bouthillier u. a. (`bouthillier2021variance`) | MLSys 2021; 2103.03098 | mehrere Varianzquellen, 51× billiger | ok |
| Agarwal u. a. (`agarwal2021precipice`) | NeurIPS 2021; 2108.13264 | IQM, Bootstrap | ok |
| Jaiswal u. a. (`jaiswal2024truth`) | ICLR 2024; 2310.01382 | Perplexität übersieht Verluste | ok |
| Pfister, Wunderle, Hotho: LLäMmlein (`pfister2024llammlein`) | ACL 2025, 2227–2246; 2411.11171 | deutsche Modelle 120M/1B/7B | ok; Lizenz „RAIL-M, research-only“ offen (Modellkarte sagt nur `license: other`) |
| Huang u. a.: Power of data (`huang2021powerofdata`) | Nat. Commun. 12:2631; 2011.01938 | Kap. 3.4 | ok (Metadaten) |
| Rahimi, Recht (`rahimi2007randomfeatures`) | NIPS 2007, 1177–1184 | Random Features | ok (Metadaten) |

## Pruning-Wichtigkeit a²·‖w_aus‖²
- **Keine Quelle gefunden**, die genau dieses Neuronen-Kriterium so angibt (kurze Websuche, kein Beweis der Abwesenheit). Nicht als neu behaupten.
- Nächste Verwandte:
  - **DKM 2006:** Spalten mit p ∝ ‖A_:j‖·‖B_j:‖ ziehen. Mit A = Aktivierungen und B = Ausgangsgewichte ist das Quadrat davon E[a_j²]·‖w_aus,j‖². Die Rangfolge ist dieselbe. **Das ist die zitierbare Herleitung.**
  - **Wanda:** |W_ij|·‖X_j‖ je Gewicht; über die ausgehenden Gewichte quadratisch summiert ergibt das ‖X_j‖²·‖W_:j‖². Die Summierung ist unsere Umformung, nicht Wandas Verfahren.
  - Norm der Ausgangsgewichte als Neuronenkriterium und rekonstruktionsfehlerbasiertes Neuronen-Pruning (z. B. POEM, Kamma und Wada 2025) gibt es; die Formeln dort nicht geprüft.
- Hinweis zu `INSTITUT/erkundung/AUDIT_WELLE3.md:137`: Je Einzeleingabe ordnen |a|·‖w_aus‖ und a²·‖w_aus‖² gleich; die Arme unterscheiden sich nur durch die Mittelung (E|a| gegen E[a²]).

## Korrekturliste (K1–K8 in den Texten erledigt; Datei:Zeile = Stand vor der Korrektur)
| Nr. | Datei:Zeile | Behauptung | Korrektur | Stand |
|---|---|---|---|---|
| K1 | `INSTITUT/erkundung/phase2/AUDIT_PHASE2.md:53` | „QuIP# erreicht 2 Bit nur mit Hesse-bewusster Rundung und Feintuning“ | QuIP# läuft auch ohne Feintuning (QuIP#-NoFT, mit Hesse-Rundung und E8). WikiText-2, 2 Bit: 7B 8,22 statt 6,19; 13B 6,06 statt 5,35; 70B 4,16 statt 3,91 (FP16: 5,12 / 4,57 / 3,12). Richtig: „bei 7B braucht QuIP# für gute 2-Bit-Qualität zusätzlich Feintuning; bei 70B ist der Abstand klein“. | erledigt (AUDIT_PHASE2.md) |
| K2 | `INSTITUT/erkundung/phase2/AUDIT_PHASE2.md:15` | „Tang: sublineare Zeit bei sehr großem n und niedrigem Rang; flache/dichte Verteilungen; Unverzerrtheit wichtig“ | Tang: O(poly(k)·log(mn)) nur, **wenn die Matrix schon in einer Datenstruktur mit ℓ2-Sampling-Zugriff liegt**; Ergebnis ist eine Näherung (Rang k). „Flache Verteilungen“ und „Unverzerrtheit“ stehen nicht bei Tang. | erledigt (AUDIT_PHASE2.md) |
| K3 | `JUGEND_FORSCHT/arbeit/kap03_literatur.md:6` | Fastfood „O(N log N) Zeit und O(N) Speicher“ | O(n log d) Zeit, O(n) Speicher (n Basisfunktionen, d Eingabedimension). | erledigt (kap03_literatur.md) |
| K4 | `JUGEND_FORSCHT/arbeit/quellen.md` (Eintrag Le), `JUGEND_FORSCHT/mathe_hilfe/auftrag.md:140` | Titel „Approximating Kernel Expansions …“ mit ICML 2013 | ICML-Titel: „Fastfood – Computing Hilbert Space Expansions in loglinear time“, PMLR 28(3):244–252. arXiv-Fassung (2014): „Fastfood: Approximate Kernel Expansions in Loglinear Time“. | erledigt (quellen.md, auftrag.md) |
| K5 | `INSTITUT/erkundung/phase2/AUDIT_PHASE2.md:62` | „KV-Rotation hilft bei Schlüssel-Ausreißerkanälen (KIVI/QuaRot)“ | KIVI rotiert nicht: zeigt Ausreißerkanäle in den Keys und quantisiert deshalb pro Kanal. Für Rotation nur QuaRot zitieren. | erledigt (AUDIT_PHASE2.md) |
| K6 | `INSTITUT/erkundung/phase2/AUDIT_PHASE2.md:14`, `INSTITUT/BEWERTUNGSPROTOKOLL_V2.md:92`, `INSTITUT/recherche/2026-12_vergleichen/VERGLEICHEN_RICHTIG.md:101` und `:222`, `MPI/station/quellen/pruefstand_v2.py:9` | „Ausreißer erst ab etwa 6,7 Mrd.“ | Zahl stimmt (OPT, alle Schichten). Ergänzen: erste Ausreißer schon in etwa 25 % der Schichten bei kleineren Modellen, und die Autoren vermuten, dass Perplexität (Datenmenge/-qualität) mehr zählt als die Größe. Nicht als harte Größengrenze für alle Modelle verwenden. | erledigt (AUDIT_PHASE2.md, BEWERTUNGSPROTOKOLL_V2.md, VERGLEICHEN_RICHTIG.md, quellen/pruefstand_v2.py; Job-Kopien unter MPI/station/jobs/ unverändert) |
| K7 | `INSTITUT/ideen_folien/serien/a_7.py:182` | „Die varianzminimale Wahl ist nach Needell p ~ ‖g‖“ | Needell u. a. ziehen nach **Lipschitz-Konstanten** (Schranken der Gradientennorm). p ∝ momentane Gradientennorm: Zhao und Zhang 2015 (auch Katharopoulos und Fleuret 2018) zitieren. `born_sampling.py:352` ist richtig. | erledigt (a_7.py, IDEEN_QIRE.pptx) |
| K8 | `VORHABEN/GROSSMODELL_AUF_PI5.md:25` | „Erfahrungsgemäß bringt das 2–3× mehr Token/s“ | Leviathan u. a.: 2–3× für T5-XXL auf Beschleunigern. Für einen Pi 5 (speicherbandbreitenbegrenzt) nicht belegt; selbst messen. | erledigt (GROSSMODELL_AUF_PI5.md) |

## Offene Lücken in `JUGEND_FORSCHT/arbeit/quellen.md` (jetzt füllbar)
- Huang u. a. (2021): Eintrag `huang2021powerofdata`.
- Rahimi und Recht (2007), in Kap. 3.1 zitiert: `rahimi2007randomfeatures`.
- Venues: QuaRot = NeurIPS 2024, SpinQuant = ICLR 2025, Fastfood = siehe K4.
- Nicht Teil dieser Prüfung: Livni, Sindhwani, Yang (Deep Fried), Yu (SORF), Landman, Jafari und die übrigen Quantenquellen.
