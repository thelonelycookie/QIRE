# -*- coding: utf-8 -*-
"""Kuratierte Literaturdaten fuer QIRE (R5.3). Einzige Quelle der Wahrheit fuer
literatur.bib, notizen.md und neuheit_index.json (erzeugt von erzeuge.py).

REGELN
- Nur Angaben, die in INSTITUT/recherche/*, NEUHEIT_BORN_MAGIE.md, den Handovern
  oder A/sources/literature_cards/ stehen. Was dort fehlt: None (= unvollstaendig).
- status: "Volltext" (Institut hat das PDF gelesen), "Abstract" (Abstract gelesen),
  "Auszug" (nur Suchtreffer/Snippet), "nur Titel".
- qire: QIRE-Bezug (Befund-/Ideen-IDs, Linien). neuheit: Ergebnis der
  Neuheitspruefung zu dieser Arbeit (Rolle als Nachbar/Vorlaeufer/Gegenbefund).
- begriffe: Schlagwoerter (Schluessel in neuheit_index.json).
"""

# Felder: key, arxiv, autoren, jahr, titel, venue, kern, qire, neuheit, status, begriffe
_E = []


def A(key, arxiv, autoren, jahr, titel, venue, kern, qire, neuheit, status, begriffe):
    _E.append(dict(key=key, arxiv=arxiv, autoren=autoren, jahr=jahr, titel=titel, venue=venue,
                   kern=kern, qire=qire, neuheit=neuheit, status=status, begriffe=begriffe))


# ---------------------------------------------------------------- Clifford / Magie (Linie B, I-001, I-036)
A("ravi2022cafqa", "2202.12924", "Ravi, Gokhale et al. (weitere Autoren in der Recherche nicht verifiziert)", 2022,
  "CAFQA: A classical simulation bootstrap for variational quantum algorithms (Clifford Ansatz For Quantum Accuracy)", None,
  "Reiner Clifford-Ansatz, Parameter per Bayes-Optimierung im diskreten Clifford-Raum, klassisch simuliert; Startpunkt fuer VQE (ca. 99 % der Korrelationsenergie ueber Hartree-Fock, 2,5x schnellere Konvergenz).",
  "B (Magie als Kompression), I-001, I-005, I-036, Q-020",
  "Naechster Nachbar von QIRE-B, aber Clifford als INITIALISIERUNG vor dem Training (Ziel VQE-Energie); QIRE rundet NACH dem Training und nutzt das Ergebnis als Endmodell/Kompressionsmass. Abgrenzung in der Arbeit Pflicht (Verwechslungsgefahr).",
  "Abstract", ["clifford-initialisierung", "clifford-suche-diskret", "magie-kompression", "vqe"])
A("cafqa_folge_2308_11616", "2308.11616", None, None, "(Folgearbeit zu CAFQA, Titel in der Recherche nicht genannt)", None,
  "Laut ideen.json vom Institut notiert; Inhalt in den Recherchedateien nicht beschrieben.", "I-001",
  "Als CAFQA-Folgearbeit gefuehrt; keine eigene Neuheitsbewertung.", "nur Titel", ["clifford-initialisierung"])
A("cheng2022clifford_init", "2207.01539", "Cheng, Khosla, Self, Lin, Li, Medina, Kim", 2022,
  "Clifford Circuit Initialisation for Variational Quantum Algorithms", None,
  "Simulated Annealing ueber Clifford-Parameterpunkte als Vor-Optimierung fuer VQAs; Domaene Quantenchemie; Autoren nennen Skalierungsgrenzen.",
  "I-005, I-036 (methodisch naechste Suche: SA ueber Cliffords), B",
  "Clifford als Start, nicht als Endmodell; keine Magiezaehlung, keine Kompression.", "Volltext",
  ["clifford-initialisierung", "clifford-suche-diskret", "simulated-annealing"])
A("stabilizer_bootstrap2024", "2412.11356", None, 2024, "The Stabilizer Bootstrap of Quantum Machine Learning with up to 10000 qubits", None,
  "Stabilizer-Bootstrap fuer Quantum Neural Networks: Optimierung im Clifford-Raum vor dem Quantenlauf; Simulation bis 10000 Qubits; Verbesserung je nach Observablen und Datenmenge.",
  "B, I-001", "Inhaltlich am naechsten an Aussage B (QML + Clifford), aber Bootstrap/Initialisierung, keine Rundung einer trainierten Schicht.",
  "Auszug", ["clifford-initialisierung", "clifford-suche-diskret", "qml"])
A("kulshrestha2024qadaprune", "2408.13352", "Kulshrestha et al.", 2024, "QAdaPrune: Adaptive Parameter Pruning For Training Variational Quantum Circuits", None,
  "Adaptives Parameter-Pruning (Parameter nahe 0 entfernen) fuer VQCs mit vergleichbarer Leistung.", "I-001 (Clifford-Rundung nach Verlustanstieg)",
  "Pruning, nicht Clifford-Rundung; Auswahlregel Naehe zu 0.", "Auszug", ["pruning-pqc", "magie-kompression"])
A("kissinger2020t_reduktion", None, "Kissinger, van de Wetering", 2020, "Reducing the number of non-Clifford gates in quantum circuits", "Phys. Rev. A 102 (2020)",
  "T-Zahl-Reduktion im ZX-Kalkuel, inkl. Parameter-Elimination fuer variationale Schaltungen; aequivalenzerhaltend.", "B",
  "Compiler-Perspektive; nicht lernend/approximativ.", "Auszug", ["t-zaehlung", "zx-kalkuel"])
A("t_count_numerisch2026", "2603.25101", None, 2026, "T Count as a Numerically Solvable Minimization Problem", None,
  "T-Zahl-Minimierung; Rundung von Rz-Winkeln auf Clifford/T mit Binaersuche unter Synthesegrenze.", "B", "Compiler-Perspektive, nicht ML-Leistung.", "Auszug", ["t-zaehlung"])
A("nqs_magie2024", "2403.00919", None, 2024, "Retrieving non-stabilizerness with Neural Networks", None,
  "Magie von Neural Quantum States.", "B, LABORBUCH (Neuheit I-002/I-035)", "Verwandt, andere Frage (Vielteilchen-Wellenfunktionen).", "Auszug", ["nichtstabilizerness-nqs"])
A("nqs_nonstab2025", "2502.09725", None, 2025, "Non-stabilizerness of Neural Quantum States", "Phys. Rev. Research (laut Recherche)",
  "Monte-Carlo-Verfahren zur Magiemessung in beliebigen variationellen Wellenfunktionen (NQS).", "B, Magie-Konzentration",
  "Magie-Konzentrationsverteilungen in Vielteilchensystemen, kein Bild-Klassifikator.", "Auszug", ["nichtstabilizerness-nqs", "magie-konzentration"])
A("nqs_nonstab_regime2026", "2603.28646", None, 2026, "Neural Quantum States in Non-Stabilizer Regimes", None,
  "Nicht-Stabilizerness bestimmt Kompression/Darstellungseffizienz von RBMs (laut Snippet).", "B",
  "Naechstes 'Magie <-> Kompression'-Motiv, aber fuer Vielteilchen-Wellenfunktionen, nicht Netzschichten.", "Auszug", ["nichtstabilizerness-nqs", "magie-kompression"])
A("maronese2026expressibility", "2506.13605", "Maronese, Ferrari, Vandelli, Dragoni", 2026, "High-expressibility Quantum Neural Networks using only classical resources", "Quantum Mach. Intell. 2026",
  "Clifford-erweiterte MPS naehern die Haar-Verteilung schneller an (Verschraenkung und Magie).", "B, Magie-Dosis",
  "Expressibilitaet statt Kompression; keine Klassifikationsergebnisse.", "Abstract", ["nichtstabilizerness-qml", "expressibilitaet", "tensornetz"])
A("kyriienko2025diskret", "2510.01154", "Kyriienko, Umeano, Holmes", 2025, "Advantage for Discrete Variational Quantum Algorithms in Circuit Recompilation", None,
  "Diskrete Winkel in VQAs, hohe Magie; Kompilierung.", "B", "Kompilierung statt ML-Kompression.", "Auszug", ["diskrete-winkel", "t-zaehlung"])
A("xu2025butterflyquant", "2509.09679", "Xu u. a.", 2025, "ButterflyQuant", None,
  "Lernbare Givens-Butterfly (n/2*log2 n stetige Winkel) ersetzt die feste Hadamard-Rotation als Vorverarbeitung fuer 2-Bit-Gewichtsquantisierung von LLaMA-2; Winkel bleiben stetig; Hadamard als Spezialfall.", "T-Linie (Butterfly), B, T-ternaer",
  "Keine Clifford-/Magie-Betrachtung; Pflichtzitat (Volltext gelesen).", "Volltext", ["butterfly", "quantisierung", "hadamard-walsh"])
A("quantum_resources2024", "2409.13008", None, 2024, "Quantum resources of quantum and classical variational methods", "Mach. Learn.: Sci. Technol. (IOP, laut Recherche)",
  "Verbindet Nicht-Stabilizerness mit Aufgabenleistung bei Quanten-Reservoir-Computing (QELM).", "I-035, I-002, Magie-Konzentration",
  "Einschlaegigste Quelle 'Magie <-> Leistung', aber Reservoir statt ueberwachter Bildklassifikation (dem Institut schon bekannt).", "Auszug", ["nichtstabilizerness-qml", "reservoir-computing", "magie-konzentration"])
A("stabilizer_klassifikator2025", "2511.09430", None, 2025, "A hybrid variational quantum circuit approach for stabilizer states classifiers", None,
  "Klassifikation von Zustaenden nach Magie-Gehalt (CNN erkennt Nicht-Stabilizer-Zustaende).", "B", "Magie als Klassenmerkmal, nicht Magie in einem trainierten Klassifikator.", "Auszug", ["nichtstabilizerness-qml"])
A("zx_parametrisiert2024", "2401.12877", None, 2024, "Optimal compilation of parametrised quantum circuits", None,
  "ZX-Vereinfachung fuer parametrisierte Schaltungen; Elimination redundanter freier Parameter.", "I-001", "Kein nachtraegliches Runden gelernter Winkel auf pi/2.", "Auszug", ["t-zaehlung", "zx-kalkuel"])
A("clifford_perturbation_em2024", "2412.09518", None, 2024, "Clifford Perturbation Approximation for Quantum Error Mitigation", None,
  "Winkel nahe an Clifford gehalten; Zweck Fehlerminderung.", "I-001", "Anderer Zweck (Fehlerminderung).", "Auszug", ["clifford-naehe", "fehlerminderung"])
A("rotations_hadamard2024", "2407.07846", None, 2024, "Optimal number of parametrized rotations and Hadamard gates ...", None,
  "Parameterreduktion in PQCs (Gatterzahl-Minimierung).", "I-001", "Anderer Fokus, nicht Magie-Konzentration.", "Auszug", ["pruning-pqc"])
A("ncc_ws2023", None, None, 2023, "Warm Starting Variational Quantum Algorithms with Near Clifford Circuits (NCC-WS)", "Electronics 12(2):347 (MDPI)",
  "Pretraining mit Nahe-Clifford-Schaltungen zur Initialisierung von PQCs.", "B, I-001", "Genre 'Clifford als Start'; HTTP 403, nur Snippet gelesen.", "Auszug", ["clifford-initialisierung"])
A("vqa_eft2024", None, None, 2024, "Variational Quantum Algorithms in the era of Early Fault Tolerance", "ACM/ISCA 2024 (DOI 10.1145/3695053.3731112)",
  "Partial QEC korrigiert Clifford-Teile exakt, Rz(theta) per Magic-State-Injection.", "I-015, I-034 (Hybrid-Kaskade)",
  "Verwandtes Konzept 'Clifford billig, Magie teuer' im Fehlerkorrektur-Kontext; Abgrenzung der Kaskade noetig.", "Auszug", ["magic-state-kosten", "hybrid-kaskade"])
A("adaptive_pruning_qfim2024", None, None, 2024, "Adaptive pruning algorithm using a quantum Fisher information matrix for PQCs", "Quantum Machine Intelligence 2024 (Springer, doi 10.1007/s42484-024-00221-9)",
  "Entfernt Winkel nahe 0 mittels Quantum-Fisher-Information.", "I-001", "Andere Auswahlregel (nicht Verlustanstieg-Ranking auf Clifford-Gitter).", "Auszug", ["pruning-pqc"])
A("anticoncentration2025", "2502.20455", None, 2025, "Anticoncentration in Clifford Circuits and Beyond: Pseudo-Magic States", None,
  "Magie-Konzentrationsverteilungen in Zufallsschaltungen.", "Magie-Konzentration", "Andere Systemklasse.", "Auszug", ["magie-konzentration"])
A("sre_ml2025", "2509.16799", None, 2025, "A Study on Stabilizer Renyi Entropy Estimation using Machine Learning", None,
  "SRE-Schaetzung per Random Forest/SVR an zufaelligen/strukturierten Schaltungen.", "I-002, I-035", "Schaetzt SRE; QIRE fragt, ob SRE den Magiebedarf VORHERSAGT.", "Auszug", ["sre", "magiebedarf-praediktor"])
A("sre_gnn2025", "2511.23224", None, 2025, "Nonstabilizerness Estimation using Graph Neural Networks", None,
  "SRE-Schaetzung per GNN aus Schaltungsgraph.", "I-002, I-035", "Wie 2509.16799.", "Auszug", ["sre", "magiebedarf-praediktor"])
A("no_reference_free2026", "2606.22331", None, 2026, "No Reference-Free Generalization in Quantum Machine Learning", None,
  "Fehlender Referenzrahmen im Hilbertraum bei zu wenig Trainingszustaenden; kein Magie-Bezug.", "I-035", "Nicht einschlaegig; bestaetigt eher die Luecke.", "Volltext", ["generalisierung-qml"])
A("mnisq2026", None, None, 2026, "MNISQ: A Large-Scale Quantum Circuit Dataset", "Nature Scientific Data (doi 10.1038/s41597-026-07493-9)",
  "Grosser Quantenschaltungs-Datensatz.", "I-024", "Ohne Magie-Bezug.", "nur Titel", ["datensaetze-qml"])
A("lipardi2026magic_qas", "2605.03932", "Lipardi et al.", 2026, "Magic-Informed Quantum Architecture Search", None,
  "MCTS + GNN steuern die Magie (SRE) von Kandidatenschaltungen; getestet auf Grundzustandsenergien/Zustandsapproximation.", "B",
  "Magie als Suchsignal, nicht Kosten/Nutzen je Aufgabe; nicht auf Klassifikation getestet.", "Abstract", ["magie-suchsignal", "architektursuche", "sre"])
A("nonstab_optimierung2025", "2505.17185", None, 2025, "Role of Nonstabilizerness in Quantum Optimization", None,
  "Magie in Quantenoptimierung.", "B", "Magie als Suchkriterium.", "Auszug", ["nichtstabilizerness-qml"])
A("qrc_magie2026", "2607.12035", None, 2026, "Quantum magic and non-commutativity as computational resources in QRC", None,
  "Bedingte T-Gatter regelbar; mehr Abstand vom Clifford-Punkt = bessere Leistung, korreliert mit Magie ('unverzichtbare Ressource').", "I-036, Magie-Dosis",
  "Gegenbefund zu QIRE (MNIST: Clifford-Suche = volles Training); denkbare Erklaerung: QRC braucht Magie als Merkmalserzeuger.", "Auszug", ["nichtstabilizerness-qml", "reservoir-computing", "magie-dosis"])
A("magie_vorteil2024", "2402.12246", None, 2024, "Unconditional quantum magic advantage in shallow circuit computation", "Nat. Commun. 2024",
  "Magie noetig fuer Vorteil bei bestimmten Aufgaben.", "B, Einordnung", "Theorie, andere Frage.", "Auszug", ["nichtstabilizerness-qml", "quantenvorteil"])
A("magie_vorteil_zurueck2025", "2506.19369", None, 2025, "Quantenvorteil bis auf Magie zurueckverfolgt (Gottesman-Knill-Grenze der Ein-Weg-Kommunikation; exakter Titel in der Recherche nicht angegeben)", None,
  "Quantenvorteil auf Magie zurueckgefuehrt.", "B, Einordnung", "Theorie.", "Auszug", ["nichtstabilizerness-qml", "quantenvorteil"])
A("gu2024pseudomagie", "2308.16228", "Gu, Leone, Ghosh, Eisert, Yelin, Quek", 2024, "Pseudomagic quantum states", "Phys. Rev. Lett. 132, 210602 (2024)",
  "Zustaende mit wenig Magie, fuer beschraenkte Beobachter nicht von maximaler Magie unterscheidbar; Magie nicht effizient messbar. (Titel aus Zitat abgeleitet, in der Recherche nicht woertlich genannt)", "I-002, I-035",
  "Betrifft rechenbeschraenkte Unterscheidung, nicht exakt berechnete SRE kleiner Zellen.", "Auszug", ["sre", "pseudomagie"])
A("leone2022sre", "2106.12587", "Leone, Oliviero, Hamma", 2022, "Stabilizer Renyi entropy", "Phys. Rev. Lett. 128, 050402 (2022)",
  "Gut berechenbares Magiemass ohne Minimierung; Monoton der Ressourcentheorie.", "I-002, I-035, Magie-Messung", "Standardquelle fuer SRE.", "Abstract", ["sre", "magie-mass"])
A("sre_nullitaet2026", "2608.14798", None, 2026, "Stabilizer Statistical Mechanics", None,
  "Stabilizer-Nullitaet: ganzzahliges, additives Monoton, untere Schranke fuer die T-Zahl.", "Magie-Messung", "Hintergrund.", "Auszug", ["sre", "magie-mass", "t-zaehlung"])
A("sre_xor_fwht2025", "2512.24685", None, 2025, "(schneller exakter XOR-FWHT-Algorithmus fuer SRE; Titel nicht genannt)", None,
  "Schneller exakter Algorithmus zur SRE-Berechnung ueber FWHT.", "Magie-Messung, I-036",
  "Walsh-Hadamard-Struktur der Clifford-Zelle ist die von diesen Algorithmen genutzte Struktur [EIGEN].", "Auszug", ["sre", "hadamard-walsh"])
A("sre_saettigung2025", "2406.04190", None, 2025, "(Saettigung der SRE als Komplexitaetsmass)", "Quantum 2025 (q-2025-07-21-1801)",
  "SRE-Saettigung als Komplexitaetsmass.", "Magie-Messung", "Hintergrund.", "Auszug", ["sre"])
A("sim_verrauschte_magie2026", "2601.10111", None, 2026, "Klassische Simulation mit verrauschten Magiezustaenden", None,
  "Klassische Simulation mit verrauschten Magiezustaenden.", "Simulierbarkeit", "Hintergrund.", "nur Titel", ["klassische-simulierbarkeit", "clifford-naehe"])
A("bravyi2016gosset", "1601.07601", "Bravyi, Gosset", 2016, "Improved classical simulation of quantum circuits dominated by Clifford gates", "Phys. Rev. Lett. 116, 250501 (2016)",
  "Laufzeit poly + 2^(0,23 t) (Naeherung) bzw. 2^(0,5 t) (exakt) mit t = T-Zahl. (Titel aus Wissen des Katalogisierers, in der Recherche nur Autoren/Zeitschrift)", "C-hardware, Magie-Budget, I-036",
  "Standardquelle fuer 'Kosten wachsen mit der T-Zahl'.", "Auszug", ["klassische-simulierbarkeit", "stabilizer-rang", "t-zaehlung"])
A("bravyi2019lowrank", "1808.00128", "Bravyi et al.", 2019, "Simulation of quantum circuits by low-rank stabilizer decompositions", None,
  "Kosten wachsen exponentiell nur in der Zahl der Nicht-Clifford-Gatter.", "Magie-Budget", "Standardquelle.", "Abstract", ["klassische-simulierbarkeit", "stabilizer-rang"])
A("begusic2023clifford_perturbation", "2306.04797", "Begusic, Chan (laut Recherche)", 2023, "Clifford Perturbation Theory", None,
  "Winkel nahe Clifford, Pauli-Pfade abschneiden.", "I-001", "Genau die Winkelnaehe nach dem Runden.", "Auszug", ["clifford-naehe", "klassische-simulierbarkeit"])
A("shallow_magic_depth2025", "2409.13809", None, 2025, "Classical Simulability of Quantum Circuits with Shallow Magic Depth", "PRX Quantum 6, 010337 (2025)",
  "Wo die Magie sitzt (Verteilung ueber Tiefe) bestimmt die Simulierbarkeit.", "Magie-Budget", "Hintergrund.", "Auszug", ["klassische-simulierbarkeit", "magie-tiefe"])
A("gottesman1998", "quant-ph/9807006", "Gottesman", 1998, "The Heisenberg representation of quantum computers", None,
  "Gottesman-Knill: Stabilizer-Schaltungen klassisch effizient simulierbar.", "Linie Clifford, ehrliche Formulierung", "Standardquelle.", "Abstract", ["gottesman-knill", "klassische-simulierbarkeit"])
A("aaronson2004chp", "quant-ph/0406196", "Aaronson, Gottesman", 2004, "Improved simulation of stabilizer circuits", "Phys. Rev. A 70, 052328 (2004)",
  "CHP-Simulation fuer tausende Qubits; Stabilizer-Simulation ist parity-L-vollstaendig.", "Linie Clifford", "Standardquelle.", "Abstract", ["gottesman-knill", "klassische-simulierbarkeit"])
A("dehaene2003clifford", "quant-ph/0304125", "Dehaene, De Moor", 2003, "Clifford group, stabilizer states, and linear and quadratic operations over GF(2)", "Phys. Rev. A 68, 042318 (2003)",
  "Clifford-Gruppe ~ Gruppe aus linearen/quadratischen Operationen ueber GF(2) (Bruhat-/Quadratform-Darstellung). (Titel aus Wissen, in der Recherche nur Kurzbeschreibung)", "I-036-v3 (quadratische Vorzeichenmaske)",
  "Pflichtzitat fuer die Quadratform-Darstellung der Clifford-Gruppe.", "Auszug", ["clifford-quadratform", "graphzustaende", "gf2"])
A("hein2003schmidt", "quant-ph/0307130", "Hein et al. (laut Recherche)", 2003, "Multiparty entanglement in graph states", None,
  "Schmidt-Rang/-Mass fuer jede Bipartition A|B bei Graphzustaenden. (Titel aus Wissen, unvollstaendig belegt)", "Rang <-> Verschraenkung, V-kompass", "Standardwissen.", "Auszug", ["graphzustaende", "schmidt-rang"])
A("schmidt_mass2000", "quant-ph/0007081", None, 2000, "(Schmidt-Mass; Titel in der Recherche nicht genannt)", None,
  "Schmidt-Mass fuer Verschraenkung.", "V-kompass", "Hintergrund.", "nur Titel", ["schmidt-rang"])
A("gidney2024cultivation", "2409.17595", "Gidney, Shutty, Jones", 2024, "Magic state cultivation: growing T states as cheap as CNOT gates", None,
  "T-Zustaende innerhalb eines Oberflaechencode-Patches; Fehlerraten um 1e-9; Raumzeit-Kosten etwa Faktor 10 unter frueheren Verfahren.", "Hardware-Argument 'T ist teuer'", "Relativiert den T-Preis (sinkt, verschwindet nicht).", "Abstract", ["magic-state-kosten", "t-zaehlung"])
A("gidney2025cultivation_surface", "2502.01743", "Gidney", 2025, "Cultivation on the surface code", None,
  "Folgearbeit zur Oberflaechencode-Integration der Cultivation.", "Hardware-Argument", "Hintergrund.", "Auszug", ["magic-state-kosten"])
A("gidney2025rsa", "2505.15917", "Gidney", 2025, "(RSA-2048 mit < 1 Mio. verrauschter Qubits in < 1 Woche; Titel nicht genannt)", None,
  "RSA-2048 mit weniger als 1 Mio. verrauschter Qubits in unter einer Woche, u. a. durch Cultivation.", "Hardware-Argument", "Hintergrund.", "Auszug", ["magic-state-kosten"])
A("litinski2019", "1905.06903", "Litinski", 2019, "(Magic State Distillation: Not as Costly as You Think / Game of Surface Codes; Titel in der Recherche nicht genannt)", None,
  "Primaerquelle fuer T-Kosten fehlertoleranter Rechner (nicht abgerufen).", "Hardware-Argument", "Nicht gelesen.", "nur Titel", ["magic-state-kosten"])
A("bravyi_kitaev2005", "quant-ph/0403025", "Bravyi, Kitaev", 2005, "(Universal quantum computation with ideal Clifford gates and noisy ancillas)", None,
  "Magic-State-Destillation; Primaerquelle fuer 'T-Gatter verbraucht einen destillierten Magic State' (nicht abgerufen).", "Hardware-Argument", "Nicht gelesen.", "nur Titel", ["magic-state-kosten"])
A("ross_selinger2014", "1403.2975", "Ross, Selinger", 2014, "Optimal ancilla-free Clifford+T approximation of z-rotations (gridsynth)", None,
  "Ancillafrei, T-Zahl 3*log2(1/eps) + O(loglog(1/eps)).", "C-hardware (T ~ 31 k), I-001", "Standardquelle fuer Rz-Synthese.", "Auszug", ["t-zaehlung", "gate-synthese"])
A("kliuchnikov2023synthese", "2203.10064", "Kliuchnikov, Lauter, Minko, Paetznick, Petit", 2023, "(Shorter quantum circuits via single-qubit gate approximation; Titel nicht genannt)", "Quantum 7, 1208 (2023)",
  "Sequenzlaenge Faktor 7/9, gemischte Kanaele sparen ca. Faktor 2.", "T-Zaehlung", "Konstanten nicht bestaetigt.", "Auszug", ["t-zaehlung", "gate-synthese"])
A("nn_synthese2025", "2504.15990", None, 2025, "(Neuronale Netze fuer naeherungsweise Clifford+T-Synthese)", None,
  "ML-gestuetzte Synthese.", "T-Zaehlung", "Hintergrund.", "nur Titel", ["gate-synthese"])
A("almost_ft_qml2025", "2507.18954", None, 2025, "Almost fault-tolerant QML", None,
  "Nur CNOTs korrigieren, parametrisierte Einqubit-Gatter unkorrigiert; von Millionen auf wenige Tausend Qubits.", "Hardware-Argument", "Konkurrierender Weg, das Magie-Problem im QML zu umgehen.", "Auszug", ["hardware-fehlerkorrektur"])
A("meyer2025lce", "2507.06344", "Meyer, Scala, Tacchino, Lucchi", 2025, "Trainability of Quantum Models Beyond Known Classical Simulability", None,
  "Taylor-Surrogat nahe Clifford-Schaltungen und 'Linear Clifford Encoder' (einige Clifford-Gatter im Ansatz halten Gradienten konstant).", "Magie-Dosis, Clifford + wenige Nicht-Clifford",
  "Bruecke Clifford plus wenige Nicht-Clifford.", "Abstract", ["clifford-naehe", "trainierbarkeit", "dequantisierung"])
A("ivaki2025reservoir", "2510.18623", "Ivaki, Karjula, Ala-Nissila", 2025, "Optimal quantum reservoir learning in proximity to universality", "PRA 2025/26 (laut Recherche)",
  "Anteil p der Clifford-Gatter durch nicht-stabilisierende ersetzt; Leistung korreliert mit Verschraenkungsspektrum und langreichweitiger Magie; Optimum nahe Universalitaet.", "Magie-Dosis, I-036",
  "Optimum-Befund, keine Konzentration; Reservoir-Aufgaben, nicht Bildklassifikation.", "Abstract", ["nichtstabilizerness-qml", "reservoir-computing", "magie-dosis"])
A("grewal2025t_dotiert", None, "Grewal, Iyer, Kretschmer, Liang", 2025, "(Lernen von t-dotierten Stabilizerzustaenden; Titel nicht genannt)", "Quantum 9, 1907 (2025); Einzelkopie-Variante Quantum 8, 1250 (2024)",
  "Lernzeit poly(n, 2^t, 1/eps) fuer Zustaende aus Clifford + t Nicht-Clifford-Gattern.", "Magiebedarf M50", "Naechster Verwandter von 'Magie bestimmt Lernkosten', aber nicht dasselbe wie M50.", "Auszug", ["nichtstabilizerness-qml", "lernbarkeit-stabilizer"])
A("wang2026lernbar_nicht_simulierbar", "2608.02325", "Wang, Du, Tao", 2026, "Learnable yet not simulable: a quantum resource theory of learning models", None,
  "Dynamische Stabilizer-Entropie (DSE); Schaltungsfamilien, die ein Surrogat lernt, aber nicht aus der Beschreibung emulierbar sind.", "Trainierbar vs. simulierbar", "Praezisest neue Form 'lernbar, aber nicht simulierbar'.", "Auszug", ["trainierbarkeit", "dequantisierung", "sre"])
A("entanglement_geometry_2607_17872", "2607.17872", None, 2026, "Entanglement geometry separates circuit cutting, classical hardness, and trainability", None,
  "Nur Titel gesehen.", "Rang <-> Verschraenkung (Etappe 2)", "Vor Etappe 2 pruefen.", "nur Titel", ["verschraenkung", "trainierbarkeit"])

# ---------------------------------------------------------------- Dequantisierung / Simulierbarkeit / Benchmarks
A("bowles2024better", "2403.07059", "Bowles, Ahmed, Schuld", 2024, "Better than classical? The subtle art of benchmarking quantum machine learning models", None,
  "12 QML-Modelle x 6 binaere Aufgaben (160 Datensaetze): klassische Out-of-the-box-Modelle gewinnen; Entfernen der Verschraenkung schadet oft nicht.", "FORSCHUNGSMETHODIK, Kernaussage, Clifford-Einordnung",
  "Kontext/Warnung zur Benchmarkwahl.", "Abstract", ["benchmark-qml", "quantenvorteil", "klassische-simulierbarkeit"])
A("bermejo2024qcnn", "2408.12739", "Bermejo et al.", 2025, "QCNNs are (effectively) classically simulable", "PRX Quantum",
  "Klassische Surrogate erreichen oder uebertreffen QCNNs; 'locally easy' Datensaetze.", "Kernaussage, Einordnung", "Warnung zur Benchmarkwahl.", "Abstract", ["klassische-simulierbarkeit", "benchmark-qml", "dequantisierung"])
A("cerezo2025bp_sim", "2312.09121", "Cerezo et al.", 2025, "Does provable absence of barren plateaus imply classical simulability?", "Nat. Commun. 2025",
  "Trainierbarkeit und klassische Simulierbarkeit haengen oft zusammen (Fall fuer Fall, kein allgemeiner Satz).", "Kernaussage, Einordnung", "Hintergrund.", "Abstract", ["klassische-simulierbarkeit", "trainierbarkeit", "dequantisierung"])
A("delorenzis2025qelm", "2509.06873", "De Lorenzis et al.", 2025, "Entanglement and Classical Simulability in Quantum Extreme Learning Machines", None,
  "MNIST, Fashion-MNIST, CIFAR-10; moderate Verschraenkung, klassisch simulierbar, nuetzliche Merkmale.", "I-036, Clifford-Zelle als QELM-Analogie", "Literaturanker (Vergleich auf denselben Datensaetzen).", "Abstract", ["reservoir-computing", "klassische-simulierbarkeit", "qml-bilder"])
A("qelm_bilder2024", "2409.00998", None, 2024, "Quanten-ELM fuer Bilder (Titel nicht woertlich genannt)", None,
  "Festes Quantenreservoir + klassischer Auslesekopf verbessert Klassifikation; Messwahrscheinlichkeiten als Merkmale.", "Kernaussage", "Mittlere Naehe.", "Auszug", ["reservoir-computing", "qml-bilder"])
A("schuld2021encoding", "2008.08605", "Schuld, Sweke, Meyer", 2021, "Effect of data encoding on the expressive power of variational quantum machine learning models", "Phys. Rev. A 103, 032430",
  "Modelle als Fourier-Reihen; Kodierung bestimmt das Spektrum. (Amplitudenkodierung: polynomial in den Eingaben [EIGEN-Einordnung].)", "Clifford-Zelle (quadratische Merkmale)", "Standardquelle.", "Abstract", ["dequantisierung", "datenkodierung", "fourier-modell"])
A("landman2023rff", "2210.13200", "Landman et al.", 2023, "Classically approximating variational quantum machine learning with random Fourier features", "ICLR 2023 (laut Recherche)",
  "VQCs mit Hamilton-Kodierung klassisch per Random Fourier Features approximierbar.", "I-038 (Wirkung klassisch)", "Stuetzt 'Wirkung klassisch'.", "Auszug", ["dequantisierung", "zufallsmerkmale"])
A("schreiber2023surrogat", "2206.11740", "Schreiber, Eisert, Meyer", 2023, "Classical surrogates for quantum learning models", "PRL 2023",
  "Re-uploading-Modelle sind abgeschnittene Fourier-Reihen mit klassischen Surrogaten. (Titel aus Wissen, in der Recherche nicht genannt)", "Dequantisierung", "Hintergrund.", "Auszug", ["dequantisierung", "fourier-modell"])
A("surrogat_skalierbar2025", "2508.06131", None, 2025, "(Skalierbarkeit klassischer Surrogate fuer Quantenmodelle)", None,
  "Skalierbarkeit der Surrogate.", "Dequantisierung", "Hintergrund.", "nur Titel", ["dequantisierung"])
A("shin2024tn_dequant", "2307.06937", "Shin, Teo, Jeong", 2024, "Dequantizing quantum machine learning models using tensor networks", "Phys. Rev. Research 6, 023218",
  "VQML-Modelle sind Teilklasse von MPS-Modellen mit eingeschraenkten Koeffizienten. (Titel aus Wissen)", "Dequantisierung", "Hintergrund.", "Auszug", ["dequantisierung", "tensornetz"])
A("gilfuster2025", "2406.07072", "Gil-Fuster, Gyurik, Perez-Salinas, Dunjko", 2025, "(Trainierbarkeit und Dequantisierung; Titel nicht genannt)", "ICLR 2025",
  "Formale Definition von Trainierbarkeit und Dequantisierung; ob erstes letzteres impliziert.", "Dequantisierung", "Ergebnis nicht gelesen.", "Auszug", ["dequantisierung", "trainierbarkeit"])
A("goh2025gsim", "2308.01432", "Goh, Larocca, Cincio, Cerezo, Sauvage", 2025, "(g-sim: Simulation ueber die Lie-Algebra)", "Phys. Rev. Research 7, 033266",
  "Effizient, wenn DLA-Dimension polynomiell; Magiezustaende als Anfangszustand moeglich.", "Lie-Algebra/T-006", "Hintergrund.", "Auszug", ["lie-algebra", "klassische-simulierbarkeit"])
A("rudolph2023lowesa", "2308.09109", "Rudolph, Fontana, Holmes, Cincio", 2023, "(LOWESA: Pauli-Propagations-Surrogat)", None,
  "Rekonstruiert Erwartungswert-Landschaften (127-Qubit-Ising, Minuten bis Stunden auf Laptop).", "Dequantisierung", "Hintergrund.", "Auszug", ["dequantisierung", "pauli-propagation"])
A("angrisani2025pauli", "2409.01706", "Angrisani et al.", 2025, "(Pauli-Propagation, klassische Schaetzung)", "PRL 2025",
  "Klassisch schaetzbar fuer die meisten zufaelligen unstrukturierten Schaltungen mit einzelqubit-invarianter Verteilung.", "Dequantisierung", "Hintergrund.", "Auszug", ["dequantisierung", "pauli-propagation"])
A("heyraud2023", None, "Heyraud et al.", 2023, "(Gradientenvarianz zufaellig initialisierter Schaltungen ueber Clifford-Abbildung)", "PRX Quantum 4, 040335 (doi 10.1103/PRXQuantum.4.040335)",
  "Gradientenvarianz exakt ueber Abbildung auf Clifford-Schaltungen berechenbar.", "Magie-Dosis/Trainierbarkeit", "Hintergrund.", "Auszug", ["trainierbarkeit", "clifford-naehe"])
A("zhang2024lernbarkeit_clifford", "2406.11805", "Zhang, Zhu, Wang", 2024, "(Lernbarkeit ueber Landschaftsfluktuation, per Clifford-Sampling schaetzbar)", None,
  "Lernbarkeit per Clifford-Sampling klassisch schaetzbar.", "Trainierbarkeit", "Hintergrund.", "Auszug", ["trainierbarkeit", "clifford-naehe"])
A("mbl_hea2024", "2403.04844", None, 2024, "Hardware-efficient ansatz without barren plateaus in any depth", None,
  "Beruht nach Sekundaerauszug auf Vielteilchen-Lokalisierung (MBL).", "Trainierbar vs. simulierbar", "Gegenbeispiel-Kandidat; Aussage nicht geprueft.", "Auszug", ["trainierbarkeit"])
A("mbl_variational2024", "2404.17560", None, 2024, "Exploiting MBL for scalable variational simulation", None,
  "Verwandt mit 2403.04844.", "Trainierbar vs. simulierbar", "Nicht geprueft.", "nur Titel", ["trainierbarkeit"])
A("mcclean2018bp", None, "McClean et al.", 2018, "Barren plateaus in quantum neural network training landscapes", "Nat. Commun. 9, 4812",
  "Gradientenvarianz tiefer zufaelliger PQCs faellt exponentiell mit der Qubitzahl.", "Trainierbarkeit", "Standardquelle.", "Auszug", ["trainierbarkeit", "barren-plateaus"])
A("schuld_killoran2022", "2203.01340", "Schuld, Killoran", 2022, "Is quantum advantage the right goal for quantum machine learning?", "PRX Quantum 3, 030101",
  "Aufruf, 'Quantenvorteil' als dominantes Ziel zu hinterfragen. (Titel aus Wissen)", "Einordnung", "Hintergrund.", "Auszug", ["quantenvorteil", "benchmark-qml"])
A("larocca2025uebersicht", "2405.00781", "Larocca et al.", 2025, "(Uebersicht ueber Barren Plateaus)", "Nature Reviews Physics (s42254-025-00813-9)",
  "Uebersichtsartikel.", "Trainierbarkeit", "Hintergrund.", "nur Titel", ["trainierbarkeit", "barren-plateaus"])
A("larocca2021lie", "2109.11676", "Larocca u. a.", 2021, "(Saettigung beim Rang der dynamischen Lie-Algebra)", None,
  "Kritische Parameterzahl M_c <= dim(g); QFIM-/Hessian-Rang saettigen bei dim(g)-1; Berechnungs-Phasenuebergang der Trainierbarkeit.", "T-006 / Lie-Skalierung (v5)", "Volltext-Zeile: Paper.", "Volltext", ["lie-algebra", "overparametrisierung"])
A("caro2022generalisierung", "2111.05292", "Caro et al.", 2022, "Generalization in quantum machine learning from few training data", "Nat. Commun. 2022",
  "Generalisierungsfehler <~ sqrt(T/N), T trainierbare Gatter, N Trainingsdaten. (Titel aus Wissen)", "Skalierung (Kopf dominiert die Schranke)", "Hintergrund.", "Auszug", ["generalisierung-qml", "skalierung"])
A("zhang2022gradient_skalierung", "2203.09376", "Zhang u. a.", 2022, "(Anfangsvarianz ~ 1/L haelt Gradienten polynomial)", "NeurIPS 2022",
  "Anfangsvarianz der Winkel ~ 1/L (Streuung ~ 1/sqrt(L)) hält den Gradienten polynomial statt exponentiell klein.", "T-006 (sqrt(L)-Gesetz)", "Initialisierung, kein Gewinngesetz.", "Auszug", ["trainierbarkeit", "skalierung", "initialisierung"])
A("rff_kritik_quantum2025", None, None, None, "(Kritik/Grenzen von RFF-Dequantisierung)", "Quantum 2025 (q-2025-02-20-1640)",
  "Kritik/Grenzen der RFF-Naeherung variationaler QML.", "Dequantisierung", "Hintergrund.", "nur Titel", ["dequantisierung"])
A("tang2019", "1807.04271", "Tang", 2019, "A quantum-inspired classical algorithm for recommendation systems", "STOC 2019 (Proc. 51st ACM SIGACT Symposium on Theory of Computing)",
  "Dequantisierung: klassischer Algorithmus mit Sampling-Zugang, nur polynomiell langsamer.", "Einordnung 'quantum-inspired'", "Standardquelle.", "Auszug", ["dequantisierung", "quanteninspiriert"])
A("chia2022sampling", "1910.06151", "Chia, Gilyen, Li, Lin, Tang, Wang", 2022, "Sampling-based sublinear low-rank matrix arithmetic framework for dequantizing quantum machine learning", "J. ACM 69(5) (2022); STOC 2020",
  "Ganze Klasse von QML-Beschleunigungen faellt unter Sampling-Zugriff klassisch nur polynomiell langsamer.", "Einordnung", "Standardquelle.", "Auszug", ["dequantisierung"])
A("cotler2021revisiting", "2112.00811", "Cotler, Huang, McClean", 2021, "Revisiting dequantization and quantum advantage in learning tasks", "arXiv-Preprint 2021",
  "SQ-Zugang moeglicherweise zu maechtiger Rohstoff; Vergleich evtl. unfair. (Titel aus Wissen)", "Einordnung", "Gegenposition zu Tang.", "Auszug", ["dequantisierung"])
A("quantum_inspired_survey2023", "2308.11269", None, 2023, "(Survey zu quantum-inspired/Tensor-Netz-ML)", None,
  "Survey; Begriff 'quantum-inspired' wird uneinheitlich genutzt.", "Etikett 'quantum-inspired'", "Hintergrund.", "nur Titel", ["quanteninspiriert", "tensornetz"])
A("quantum_inspired_label2026", "2604.14287", None, 2026, "(Quantum-inspired/QML Begriffsverwendung)", None,
  "Nur Snippet gesehen.", "Etikett", "Hintergrund.", "nur Titel", ["quanteninspiriert"])
A("dequant_stoc2022", None, "Gharibian, Le Gall", 2022, "Dequantizing the Quantum Singular Value Transformation: Hardness and Applications to Quantum Chemistry and the Quantum PCP Conjecture", "STOC 2022 (Proc. 54th ACM SIGACT Symposium on Theory of Computing)",
  "Dequantisierungsrahmen.", "Einordnung", "Nur im Text erwaehnt.", "nur Titel", ["dequantisierung"])
A("pitfalls_ml2020", "2011.02832", None, 2020, "Pitfalls in Machine Learning Research (laut FORSCHUNGSMETHODIK 'Pitfalls in ML Research')", None,
  "Methodikquelle.", "FORSCHUNGSMETHODIK", "Methodik.", "nur Titel", ["statistik-methodik"])
A("qml_advantages2025", "2504.15964", None, 2025, "QML advantages (Titel laut FORSCHUNGSMETHODIK)", None,
  "Methodikquelle.", "FORSCHUNGSMETHODIK", "Methodik.", "nur Titel", ["statistik-methodik", "quantenvorteil"])
A("opennovelty2026", "2601.01576", None, 2026, "OpenNovelty", None,
  "Werkzeug zur Neuheitspruefung (laut FORSCHUNGSMETHODIK).", "Neuheitspruefung", "Methodik.", "nur Titel", ["statistik-methodik", "neuheitspruefung"])

# ---------------------------------------------------------------- Born-Auslese, Quadrat, strukturierte Schichten
A("cvnn_kopf2026", "2602.15283", "Jafari, Ozcinar, Anbarjafari", 2026, "Complex-Valued Unitary Representations as Classification Heads for Improved Uncertainty Quantification in Deep Neural Networks", "arXiv-Preprint 2026",
  "Komplexer Hilbertraum, Cayley-Unitaere; Auslese per Magnitude-Softmax oder Born-Regel; Magnitude-Softmax besser kalibriert (2,4x geringerer ECE auf CIFAR-10).", "Aussage A (Born vs. linear), Q-020 P4",
  "Gegenbefund: Born NICHT besser, bei Kalibrierung schlechter; in der Diskussion von Q-020 P4 aufgreifen.", "Auszug", ["born-auslese", "klassifikationskopf", "unitaer"])
A("wellenfunktion_sprache2026", "2602.22255", None, 2026, "Deep Sequence Modeling with Quantum Dynamics: Language as a Wave Function", None,
  "Streng unitaere Dynamik (Cayley), Token-Wahrscheinlichkeit per Born-Regel; Born-Ausgabe haengt von N^2 Merkmalen ab, linear von N.", "Aussage A, T-Linie",
  "Sprachmodell mit Wellenfunktion, Ablation Born vs. linear laut Snippet; keine Butterfly-Struktur.", "Auszug", ["born-auslese", "sprachmodell", "unitaer"])
A("quantum_shortcut2026", "2608.14691", None, 2026, "The Quantum Shortcut: Complex Phase-State Dynamics Reduce the Optimization Steps of Sequence Models", None,
  "Komplexe Phasenzustands-Dynamik fuer Sequenzmodelle (Born-Regel-Ausgabe).", "Aussage A", "Nur Titel/Kontext, Inhalt nicht verifiziert.", "nur Titel", ["born-auslese", "sprachmodell"])
A("qnbm", None, None, None, "Introducing Non-Linearity into Quantum Generative Models (Quantum Neuron Born Machine)", "Papers with Code",
  "3x kleinerer Fehler bei aehnlicher Parameterzahl, QNBM vs. QCBM.", "Aussage A", "Vergleich nicht Born vs. linear.", "Auszug", ["born-auslese", "nichtlinearitaet"])
A("unitary_rnn2015", "1511.06464", None, 2015, "Unitary Evolution Recurrent Neural Networks", None,
  "Lineare Auslese (Re/Im konkateniert).", "Aussage A", "Hintergrund.", "Auszug", ["unitaer", "born-auslese"])
A("cayley_adapter2026", "2605.05914", None, 2026, "Cayley Unitary Adapters", None,
  "Cayley-Adapter in gefrorenen LLM-Projektionen, Zwei-Qubit-Bloecke.", "Aussage A, T-Linie (Adapter)", "Nur Abstract bestaetigt; Details nicht geprueft.", "Abstract", ["adapter-peft", "unitaer", "born-auslese"])
A("le2013fastfood", "1408.3060", "Le, Sarlos, Smola", 2013, "Fastfood - Computing Hilbert Space Expansions in loglinear time", "ICML 2013",
  "Hadamard*Diagonal ersetzt Gauss-Matrix; O(n log d) Zeit, O(n) Speicher; Polynomkerne nur ueber Legendre-Entwicklung (Grad 10, UCI-Regression); CIFAR-10 mit RBF.", "I-038 (Fastfood-Mischung), I-041, I-044-v2, T-ternaer",
  "Volltext gelesen: Polynomkern Grad 2 mit Hadamard auf MNIST NICHT gemessen. Strukturierte Mischung ist bekannt, nicht als eigener Befund verkaufen.", "Volltext", ["strukturierte-schichten", "hadamard-walsh", "zufallsmerkmale", "polynomkern"])
A("yang2015deepfried", "1412.7149", "Yang u. a.", 2015, "Deep Fried Convnets", "ICCV 2015",
  "Adaptive Fastfood ersetzt FC-Schichten (ImageNet gleiche Guete mit ca. halb so vielen Parametern); MNIST: Referenz Caffe-LeNet 430.500 Param.", "I-044-v2 (fairer Kopfvergleich), Idee 'Fastfood statt FC-Kopf'",
  "Volltext: kein linearer, kein budgetgleicher Gegner; Weight Decay nicht berichtet; Nichtlinearitaet nicht spezifiziert, kein Quadrat. 'Fastfood statt FC-Kopf' ist bekannt: Replikation.", "Volltext", ["strukturierte-schichten", "hadamard-walsh", "klassifikationskopf"])
A("saade2016opu", "1510.06664", "Saade u. a.", 2016, "Random Projections through Multiple Optical Scattering: Approximating kernels at the speed of light", "ICASSP 2016 (Titel aus Wissen)",
  "Zufallsprojektion durch optische Streuung, Messung |y|^2; MNIST: Kern 1,31 %, N=10.000 Projektionen ca. 2 %, linear 12 %.", "I-038, I-039-v2 (Quadrat)",
  "Volltext: |.|^2 als Merkmal bekannt, aber kein Vergleich mit ReLU/|.| und keine strukturierte Matrix.", "Volltext", ["zufallsmerkmale-opu", "quadrat-aktivierung", "born-auslese"])
A("ohana2020opu_kerne", "1910.09880", "Ohana u. a.", 2020, "Kernel computations from large-scale random features obtained by Optical Processing Units", "ICASSP 2020 (Titel aus Wissen)",
  "Optische RF = |Ux|^2, Bezug zum Polynomkern; Vergleich nur mit RBF-RF und linear.", "I-038, I-039-v2", "Volltext: keine ReLU-/|.|-Ablation, keine Hadamard-Struktur.", "Volltext", ["zufallsmerkmale-opu", "quadrat-aktivierung", "polynomkern"])
A("so2021primer", "2109.08668", "So u. a.", 2021, "Primer: Searching for Efficient Transformers for Language Modeling", None,
  "Quadriertes ReLU im Transformer-FFN; groesster Einzelgewinn.", "I-039-v2, I-045-v2, Quadrat-Aktivierung",
  "Volltext: kein Vergleich Quadrat gegen |x| und kein reines x^2; stuetzt 'Quadrat hilft gegen ReLU', nicht 'Quadrat schlaegt |x|'.", "Volltext", ["quadrat-aktivierung", "transformer-ffn"])
A("dao2022monarch", "2204.00595", "Dao u. a.", 2022, "Monarch: Expressive Structured Matrices for Efficient and Accurate Training", "ICML 2022",
  "Produkt zweier Blockdiagonalen; 1,7-2,0x schnelleres Training bei ViT/GPT-2 ohne Qualitaetsverlust; keine Schwellenbreite angegeben.", "I-041 (Zeitgewinn), T-Linie",
  "Volltext: Schwellenbreite nicht zitierbar.", "Volltext", ["strukturierte-schichten", "butterfly", "monarch"])
A("chen2022pixelfly", "2112.00029", "Chen, Dao u. a.", 2022, "Pixelated Butterfly: Simple and Efficient Sparse Training for Neural Network Models", "ICLR 2022",
  "Fussnote 4: Butterfly-Multiplikation erst ab n ca. 1.024 schneller als dicht; Pixelfly bis 2,3x schneller.", "I-041 (FWHT schneller ab N=1.024)", "Volltext: externe Bestaetigung der Schwelle n ca. 1.024.", "Volltext", ["strukturierte-schichten", "butterfly"])
A("dao2019butterfly", "1903.05895", "Dao u. a.", 2019, "Learning Fast Algorithms for Linear Transforms Using Butterfly Factorizations", "ICML 2019",
  "Butterfly-Faktorisierung lernt schnelle Transformationen.", "Butterfly-Linie", "Pflichtzitat fuer Butterfly-Faktorisierung.", "Auszug", ["butterfly", "strukturierte-schichten"])
A("moczulski2016acdc", "1511.05946", "Moczulski, M. et al.", 2016, "ACDC: A Structured Efficient Linear Layer", "ICLR 2016",
  "Diagonal*DCT*Diagonal*DCT^-1, O(N) Parameter; verschachtelt mit ReLU in CNNs.", "I-038, I-039-v2", "Hohe Naehe (Ihre genannte Familie).", "Auszug", ["strukturierte-schichten"])
A("sindhwani2015structured", None, "Sindhwani et al.", 2015, "Structured Transforms for Small-Footprint Deep Learning", "NeurIPS 2015 (Titel aus Wissen)",
  "Toeplitz-artige Matrizen, >3,5x Kompression bei Schluesselworterkennung fast ohne Verlust.", "Strukturierte Schichten", "Mittlere Naehe (Sprache).", "Auszug", ["strukturierte-schichten"])
A("yu2016sorf", "1610.09072", "Yu, Suresh, Choromanski, Holtmann-Rice, Kumar", 2016, "Orthogonal Random Features", "NeurIPS 2016 (NIPS 29)",
  "Orthogonale statt Gauss-Matrix senkt Fehler; SORF = binaere Diagonale x Walsh-Hadamard, O(d log d).", "I-038 H-C (Haar vs. Fastfood)", "Hohe Naehe.", "Auszug", ["zufallsmerkmale", "hadamard-walsh", "strukturierte-schichten"])
A("kaleidoscope2020", None, "Dao et al.", 2020, "Kaleidoscope matrices", "ICLR 2020",
  "K-Matrizen fassen jede strukturierte Matrix; ShuffleNet +5 % ImageNet.", "Strukturierte Schichten", "Hohe Naehe.", "Auszug", ["strukturierte-schichten", "butterfly"])
A("qiu2024compute", "2406.06248", "Qiu u. a.", 2024, "Compute Better Spent: Replacing Dense Layers with Structured Matrices", "ICML 2024",
  "Bei gleichem FLOP-Budget: Monarch gleich/besser als dicht, gleicher Exponent; BTT groesster Exponent.", "I-044-v2 (Epochen/Struktur)", "Volltext.", "Volltext", ["strukturierte-schichten", "skalierung"])
A("qiu2025linear", "2410.02117", "Qiu u. a.", 2025, "Searching for efficient linear layers over a continuous space of structured matrices", None,
  "Existing structured matrices do not significantly outperform dense in the compute-optimal setting.", "I-044-v2", "Volltext: erwartet, dass der Abstand Ks-Klin mit mehr Epochen schrumpft.", "Volltext", ["strukturierte-schichten", "skalierung"])
A("gonon2025kronecker_sparse", None, "Gonon et al.", 2025, "Fast Inference with Kronecker-Sparse Matrices", "ICML 2025",
  "Butterfly/Monarch-Muster: Median 1,4x schneller (FP32), nicht immer schneller als dicht.", "I-041", "Mittlere Naehe ('ab welcher Breite').", "Auszug", ["strukturierte-schichten"])
A("dao_monarch_mixer2023", "2310.12109", None, 2023, "Monarch Mixer", None,
  "Gleicht GPT-artige Transformer bei 360 M Parametern; BERT-Guete mit bis zu 27 % weniger Parametern.", "T-Linie", "Hintergrund.", "Auszug", ["strukturierte-schichten", "monarch"])
A("hadamard_klassisch_hadanet2019", "1905.10759", None, 2019, "HadaNets", None, "Hadamard-PRODUKT (elementweise), nicht Hadamard-Transformation.", "T-ternaer", "Nur Namensgleichheit; hoechstens Randzitat.", "Abstract", ["hadamard-produkt-verwechslung"])
A("hadamard_nn_2018", "1805.05421", None, 2018, "Energy Efficient Hadamard Neural Networks", None, "Hadamard-Produkt Gewicht = FP x binaer.", "T-ternaer", "Nicht verwechseln.", "Abstract", ["hadamard-produkt-verwechslung"])
A("pan2021wht", "2104.07085", "Pan u. a.", 2021, "(Schnelle Walsh-Hadamard-Schicht, multiplikationsfrei; Titel nicht genannt)", None,
  "FWHT + Smooth-Thresholding ersetzt 1x1-Faltungen in MobileNet-V2 (2,270 M -> 540 K Parameter, CIFAR-10 95,21 % -> 92,98 %); multiplikationsfreie 2x2-Hadamard-Operatoren.", "I-036-v2, T-ternaer",
  "Pflichtzitat; naechster Nachbar fuer 'Hadamard-Schicht als multiplikationsfreier Baustein' (feste +-1-Butterfly, keine Quantenschaltung).", "Abstract", ["hadamard-walsh", "multiplikationsfrei", "strukturierte-schichten"])
A("wht_cnn2025", "2506.16418", None, 2025, "(WHT-Schichten in CNNs)", None,
  "WHT-Schichten in CNNs / Hadamard-Domain-Quantisierung.", "I-036-v2", "Feste Transformationen, keine gesuchte Vorzeichenmaske mit quadrierter Auslese.", "Auszug", ["hadamard-walsh", "strukturierte-schichten"])
A("bitnet158", "2402.17764", "Ma u. a.", 2024, "BitNet b1.58", None,
  "Ternaere Gewichte {-1,0,+1}*gamma.", "T-ternaer, IDEEN", "Pflichtzitat; Vergleich Clifford-Zelle gegen BitNet-ternaer.", "Abstract", ["quantisierung-ternaer", "multiplikationsfrei"])
A("relu2_sparsitaet2024", "2402.03804", None, 2024, "ReLU^2 fuer Sparsitaet (Titel nicht woertlich genannt)", None,
  "Quadrat als Aktivierung in dichten FFN.", "I-045-v2", "Wechselwirkung 'strukturierte Mischung x Quadrat' nicht gefunden.", "Auszug", ["quadrat-aktivierung", "transformer-ffn"])
A("hadamard_adapter2024", "2407.11033", None, 2024, "Hadamard-Adapter", None,
  "Elementweise Skalierung.", "I-045-v2", "'Multiplikativ' meint Gewichtsprodukte, nicht Quadrat der Aktivierung.", "Auszug", ["adapter-peft", "hadamard-produkt-verwechslung"])
A("clifford_equivariant2023", "2305.11141", "Ruhe u. a.", 2023, "Clifford Group Equivariant Neural Networks", None,
  "Clifford-ALGEBREN/-Gruppe (Multivektoren, O(n)/E(n)-Aequivarianz).", "Namensverwechslung", "Nichts mit Clifford-Quantengattern; im Text ausdruecklich abgrenzen.", "Abstract", ["namensverwechslung"])
A("ghorbani2021kernel", "2006.13409", "Ghorbani u. a.", 2021, "When do neural networks outperform kernel methods?", None,
  "Fashion-MNIST: NN, RF, NT, RKHS vergleichbar; mit Rauschen verschlechtern sich RF/NT/RKHS schneller.", "Feste Zufallsmerkmale vs. trainierte Schicht", "Volltext.", "Volltext", ["zufallsmerkmale"])
A("ba2022onestep", "2205.01445", "Ba u. a.", 2022, "High-dimensional Asymptotics of Feature Learning: How One Gradient Step Improves the Representation", None,
  "Ein Gradientenschritt verbessert Merkmale gegenueber festen Zufallsmerkmalen. (Titel aus Wissen, Recherche: 'One Gradient Step')", "Zufallsmerkmale vs. Training", "Volltext.", "Volltext", ["zufallsmerkmale"])
A("born_text_2022", None, "Guidotti, Ferrara", 2022, "Text Classification with Born's Rule", "NeurIPS 2022 (NeurIPS 35)",
  "Text als Ueberlagerung von Woertern; Uebergangswahrscheinlichkeit nach Born-Regel; einbettbar in NN.", "Aussage A (Name 'Born')", "Gleicher Name, andere Konstruktion.", "Auszug", ["born-auslese"])
A("stoudenmire2016", "1605.05775", "Stoudenmire, Schwab", 2016, "Supervised Learning with Quantum-Inspired Tensor Networks", "NeurIPS 2016",
  "MPS-Klassifikator auf MNIST: Bonddimension m=10 ca. 5 %, m=20 ca. 2 %, m=120 0,97 % Fehler. (Titel aus Wissen)", "Parametereffizienz (MPS nicht parameterklein)", "Quantum-inspired Tensornetz-Klassifikator.", "Auszug", ["tensornetz", "quanteninspiriert", "born-auslese"])
A("livni2014", None, "Livni et al.", 2014, "On the Computational Efficiency of Training Neural Networks", "NeurIPS 2014",
  "Netze mit x^2 als Aktivierung (Polynomnetze) so ausdrucksstark wie Schwellennetze, effizient lernbar.", "Quadrat-Aktivierung", "Mittlere Naehe.", "Auszug", ["quadrat-aktivierung"])
A("karnick", None, "Kar, Karnick; Wacker et al.", None, "Random features for dot product kernels / Improved Random Features for Dot Product Kernels; TensorSketch/TensorSRHT", "JMLR (Wacker et al.)",
  "Zufallsmerkmale fuer Polynomkerne, strukturierte Sketches.", "Quadrat = Grad-2-Polynomkern", "Hohe Naehe.", "Auszug", ["polynomkern", "zufallsmerkmale"])
A("needle2", None, "cactus-compute (Projektseiten)", None, "Needle 2 'Hadamard MLP'", "Projektseiten, keine begutachtete Arbeit",
  "Form D3 (.) H(act(H(D1 (.) x) (.) D2)), drei trainierte Diagonalen, feste Walsh-Hadamard-Matrizen; Aktivierung SiLU.", "I-045, ff_gelu",
  "Naechster Nachbar; Idee 'Hadamard-Mischung, Nichtlinearitaet, Rueckmischung, 3 Diagonalen' nicht neu.", "Auszug", ["strukturierte-schichten", "hadamard-walsh", "adapter-peft"])

# ---------------------------------------------------------------- Schuesse / Information / Holevo
A("sbaiz2021singlephoton", "2008.05859", "Sbaiz, Fischbacher u. a.", 2021, "Single-Photon Image Classification", "ICLR 2021",
  "I(Klasse; 1 Schuss) auf MNIST gemessen: ohne Interferenz 22,96 % / 1,20 Bit; trainierte Unitaere 41,27 % / 2,04 Bit; ein Ziel (Einzelschuss-Kreuzentropie).", "I-040-v2 H4, Pareto Genauigkeit x Bit/Schuss",
  "Volltext: zwingend zitieren. Messgroesse bekannt; Pareto-/Strafterm nicht gefunden.", "Volltext", ["information-pro-schuss", "schusszahl", "unitaer-training"])
A("hu2023eigentasks", "2307.16083", "Hu, Angelatos, Khan u. a.", 2023, "Tackling Sampling Noise in Physical Systems for Machine Learning Applications: Fundamental Limits and Eigentasks", "Phys. Rev. X 13 (2023)",
  "Fuer 2-Designs gilt C_T = K(S+1)/(S+K): maximale Expressibilitaet => Kapazitaet verschwindet bei festem S. Schaltung wird nicht trainiert. (Titel aus Wissen)", "I-040-v2 H4 (Haar schadet bei wenigen Schuessen)",
  "Volltext: Theorie zu H4; Mass ist Kapazitaet, nicht I(Klasse;1 Schuss). Zwingend zitieren.", "Volltext", ["information-pro-schuss", "schusszahl", "reservoir-computing"])
A("recio2024singleshot", "2406.13812", "Recio-Armengol, Eisert, Meyer", 2024, "Single-shot quantum machine learning", None,
  "Definition 'single-shot'; Schranke ueber Unterscheidbarkeit (Holevo-Helstrom); generisch single-shot UND trainierbar geht nicht.", "I-040-v2", "Volltext: theoretischer Rahmen, nicht dieselbe Messung.", "Volltext", ["schusszahl", "holevo"])
A("yomo2025", "2509.20090", None, 2025, "You Only Measure Once", None,
  "Klassen <-> Gruppen von Basiszustaenden, Training auf scharfe Verteilungen fuer 1 Schuss; Schusszahl ~ 1/Marge^2.", "I-040-v2 H2", "Training auf Schussrauschen ist bekannt; H2 nicht als neu verkaufen.", "Volltext", ["schusszahl", "marge"])
A("shofar2022", "2210.06971", None, 2022, "Shot-frugal and robust quantum kernel classifiers", None,
  "Schusszahl bei Kernklassifikatoren senken; Fehlerschranken ueber Margenfehler.", "I-040-v2 H2", "Volltext.", "Volltext", ["schusszahl", "marge"])
A("firstphoton2024", "2410.17471", None, 2024, "First Photon ML (Experiment zu Sbaiz)", None,
  "Experiment: 31,0 % gegen 24,57 % klassisch.", "I-040-v2", "Volltext.", "Volltext", ["information-pro-schuss", "schusszahl"])
A("banchi2021qib", "2102.08991", "Banchi, Pereira, Pirandola", 2021, "Generalization in quantum machine learning: a quantum information standpoint", "PRX Quantum 2021 (Titel aus Wissen)",
  "Variationaler Quanten-Informationsflaschenhals L_IB = I(X:Z) - beta I(C:Z); Schuesse nur als Sonderfall.", "I-040-v2 (beta/lambda-Reihe)", "Volltext: methodisches Vorbild, andere Achse.", "Volltext", ["information-bottleneck", "schusszahl"])
A("salek2018qib", "1810.03644", "Salek u. a.", 2018, "(Quanten-Informationsflaschenhals)", None,
  "Quanten-IB als klassisch-quantenmechanischer Kanal.", "I-040-v2", "Nur Titel/Zusammenfassung gelesen.", "Auszug", ["information-bottleneck"])
A("ma2023photonen", "2307.15712", "Ma, Wang, Laydevant, Wright, McMahon", 2023, "(Stochastisches Training fuer wenige Photonen)", None,
  "MNIST 98 % bei 0,038 Photonen je MAC; Training modelliert Photodetektions-Statistik.", "I-040-v2", "'Fuer das Rauschmodell trainieren' ist bekannt.", "Volltext", ["schusszahl"])
A("ilias2026einzelschuss", "2512.20492", "Ilias, Hu, Vives, Tuereci", 2026, "(Training bei fester Schusszahl)", None,
  "Schaltung bei festem S auf das Aufgabenrisiko trainiert; fuer S->inf optimierte Parameter bleiben bei kleinem Budget nicht optimal; Bayessche Metrologie.", "I-040-v2", "Volltext.", "Volltext", ["schusszahl"])
A("fewshots2024", "2411.06600", None, 2024, "Few measurement shots challenge generalization", None,
  "Wenige Schuesse = dominante Fehlerquelle.", "I-040", "Auszug.", "Auszug", ["schusszahl", "generalisierung-qml"])
A("samplingnoise2024", "2410.14654", None, 2024, "Generalization Error with Sampling Noise", None,
  "Generalisierung leidet bei wenigen Schuessen.", "I-040", "Auszug.", "Auszug", ["schusszahl", "generalisierung-qml"])
A("qdt_info_schuss2025", "2502.11412", None, 2025, "(Information pro Schuss in Quantum Decision Trees)", None,
  "Information pro Schuss als Messgroesse.", "I-040", "Klassifikator-'Wirkungsgrad' nicht gefunden.", "Auszug", ["information-pro-schuss"])
A("amplitude_limits2025", "2503.01545", None, 2025, "Limitations of Amplitude Encoding on Quantum Classification", None,
  "Vollstaendiges Zuruecklesen der Eingabe widerspraeche Holevo.", "Holevo/Kodierung", "Auszug.", "Auszug", ["holevo", "amplitudenkodierung"])
A("holevo_n_bit2026", "2606.26312", None, 2026, "(Holevo-Grenze und Amplitudenkodierung)", None,
  "n Qubit liefern pro Kopie hoechstens n klassische Bit.", "Holevo", "Auszug.", "Auszug", ["holevo", "amplitudenkodierung"])
A("fano_2019", "1901.00555", None, 2019, "(Fano-Ungleichung; Quelle in der Recherche nur als Link)", None, "Fano: I(C;C^) >= log2 K - h2(Pe) - Pe log2(K-1).", "Holevo/Fano", "Standardwissen.", "nur Titel", ["holevo", "information-pro-schuss"])
A("audenaert2007chernoff", "quant-ph/0610027", "Audenaert et al.", 2007, "Discriminating states: the quantum Chernoff bound", "PRL 98, 160501",
  "Fehler zweier Klassenzustaende faellt wie exp(-M xi) mit der Quanten-Chernoff-Information. (Titel aus Wissen)", "Holevo/Schusszahl", "Schuss-Grenze M ~ ln(1/delta)/xi.", "Auszug", ["holevo", "schusszahl"])
A("measure_first2023", "2311.12618", None, 2023, "(Measure-first-Grenze)", None, "Feste Messstrategie hat in konstruierten Aufgaben exponentielle Nachteile.", "Holevo", "Gilt nicht direkt (Unitaere wird trainiert).", "Auszug", ["holevo"])
A("brassard2000amplitude", "quant-ph/0005055", "Brassard, Hoyer, Mosca, Tapp", 2000, "Quantum Amplitude Amplification and Estimation (Titel aus Wissen)", None,
  "Fehler eps mit O(1/eps) Orakelaufrufen statt O(1/eps^2) Schuessen.", "Holevo/Schusszahl", "Standardquelle.", "Auszug", ["amplitudenschaetzung", "schusszahl"])
A("buhrman2001fingerprint", "quant-ph/0102001", "Buhrman, Cleve, Watrous, de Wolf", 2001, "Quantum Fingerprinting", "PRL 87, 167902",
  "Gleichheitstest mit O(log n) Qubits. (Titel aus Wissen)", "Holevo", "Standardquelle.", "Auszug", ["holevo"])
A("aaronson2017shadow", "1711.01053", "Aaronson", 2017, "Shadow Tomography of Quantum States", None,
  "Õ(eps^-4 log^4 M log D) Kopien fuer M Messungen. (Titel aus Wissen)", "Holevo", "Auszug.", "Auszug", ["shadow-tomography"])
A("huang2020shadows", "2106.10190", "Huang, Kueng, Preskill", 2020, "Predicting many properties of a quantum system from very few measurements (Classical Shadows)", "Nature Phys. 16, 1050 (2020)",
  "M Eigenschaften mit O(log M) Zufallsmessungen. (arXiv-ID-Zuordnung unsicher: Recherche nennt 2412.03381 und 2106.10190)", "Holevo", "Auszug.", "Auszug", ["shadow-tomography"])
A("shadows_2412_03381", "2412.03381", None, None, "(in der Recherche zusammen mit Classical Shadows genannt)", None, "Siehe huang2020shadows.", "Holevo", "Zuordnung unklar.", "nur Titel", ["shadow-tomography"])
A("chen2022speicher", "2111.05881", "Chen, Cotler, Huang, Li", 2022, "Exponential separations between learning with and without quantum memory", "FOCS 2021 (Proc. 62nd IEEE FOCS, 2022)",
  "Ohne >= n Qubit Speicher Omega(2^((n-k)/3)) Kopien; mit Speicher O(n).", "Holevo", "Auszug.", "Auszug", ["quantenspeicher"])
A("bennett_wiesner_superdense", "0708.3062", "Bennett, Wiesner (1992)", 1992, "Superdense coding", None, "2 Bit je gesendetem Qubit mit Verschraenkung.", "Holevo", "arXiv-ID 0708.3062 als Fundstelle, Zuordnung nicht geprueft.", "Auszug", ["holevo"])

# ---------------------------------------------------------------- Daten laden / Zustandspraeparation
A("west2023approx", "2309.09424", "West et al.", 2023, "Drastic Circuit Depth Reductions with Preserved Adversarial Robustness by Approximate Encoding for Quantum Machine Learning", None,
  "Variationale, genetische, MPS-basierte Verfahren; Schaltungen zwei Groessenordnungen flacher; MNIST/Fashion, IBM-Hardware.", "UEBERGABE (approximatives Laden), Replikation",
  "'Im Kern schon publiziert' - als Replikation kennzeichnen.", "Auszug", ["approximatives-laden", "amplitudenkodierung", "zustandspraeparation"])
A("araujo2021approx", None, "Araujo", 2021, "(approximative Zustandspraeparation)", None, "Approximative Zustandspraeparation.", "UEBERGABE", "Als bekannt eingestuft.", "nur Titel", ["approximatives-laden"])
A("perezsalinas2020reupload", "1907.02085", "Perez-Salinas et al.", 2020, "Data re-uploading for a universal quantum classifier", "Quantum 4, 226",
  "Ein Qubit genuegt als universeller Klassifikator bei mehrfachem Umladen. (Titel aus Wissen)", "Datenladen", "Auszug.", "Auszug", ["datenkodierung"])
A("zhang_yung_yuan", "2108.06150", "Zhang, Yung, Yuan", 2021, "(Tiefe/Ancilla-Tradeoff bei Zustandspraeparation)", None,
  "Tiefe Omega(max{n, 2^n/(m+n)}) mit m Hilfsqubits.", "Datenladen", "Auszug.", "Auszug", ["zustandspraeparation"])
A("zustandspraep_tiefe2022", "2202.11302", None, 2022, "(Zustandspraeparation, Tiefe)", None, "Von Recherche zusammen mit 2108.06150 genannt.", "Datenladen", "Auszug.", "nur Titel", ["zustandspraeparation"])
A("shende2006", "quant-ph/0406176", "Shende, Bullock, Markov", 2006, "Synthesis of quantum logic circuits", "IEEE TCAD",
  "Zustandspraeparation 'asymptotisch optimal'. (Titel aus Wissen)", "Datenladen", "Auszug.", "Auszug", ["zustandspraeparation"])
A("zustandspraep_cnot_unter2021", "2111.03132", None, 2021, "(Untere CNOT-Schranke fuer Zustandspraeparation)", None,
  "Mindestens floor((2^n-n-1)/2) CNOTs; 10 Qubit exakt = 2047 CNOTs.", "Datenladen, C-hardware", "Primaerquelle pruefen.", "Auszug", ["zustandspraeparation"])
A("gosset_kothari", "2411.04790", "Gosset, Kothari", 2024, "Quantum State Preparation with Optimal T-Count", None,
  "eps-Naeherung beliebiger n-Qubit-Zustaende mit O(sqrt(2^n log(1/eps))) T-Gattern, untere Schranke gleich.", "Datenladen (T-Zahl des Ladens)", "Auszug; Volltextlesen offen.", "Auszug", ["zustandspraeparation", "t-zaehlung"])
A("optimal_t_sparsity2026", "2607.28260", None, 2026, "Optimal T Counts under Sparsity", None, "T-Zahl bei duenn besetzten Zustaenden (Luo-Li-Linie).", "Datenladen", "Volltextlesen offen.", "nur Titel", ["zustandspraeparation", "t-zaehlung"])
A("luo_li_sparse", "2608.00414", "Luo, Li", None, "Sparse Quantum State Preparation (Luo-Li)", None, "T-Zahl ~ sqrt(s) fuer s-duenne Zustaende (ID-Zuordnung unsicher).", "Datenladen", "Zuordnung ungeprueft.", "nur Titel", ["zustandspraeparation"])
A("holmes_matsuura", "2303.01562", "Holmes, Matsuura", 2023, "(Glatte Funktionen als MPS)", None, "Eine Lage Zwei-Qubit-Gatter, bis 20 Qubit auf Ionenfalle.", "Datenladen", "Auszug.", "Auszug", ["zustandspraeparation", "tensornetz"])
A("fourier_mps2024", "2311.07666", None, 2024, "(Fourier-Moden-MPS)", "Quantum 2024", "Bilddaten mit schnell abfallendem Fourier-Spektrum haben kleinen Schmidt-Rang.", "Datenladen", "Autoren nicht geprueft.", "Auszug", ["zustandspraeparation", "tensornetz"])
A("dilip2022mps", "2204.11170", "Dilip, Liu, Smith, Pollmann", 2022, "(MPS-Korrespondenz fuer Zustandspraeparation)", "PRR 4, 043007", "11 Qubit mit Tensornetz-Niveau.", "Datenladen", "Auszug.", "Auszug", ["zustandspraeparation", "tensornetz"])
A("mps_logtiefe2023", "2307.01696", None, 2023, "(log-Tiefe-MPS-Praeparation)", None, "Titel/Auszug.", "Datenladen", "Auszug.", "nur Titel", ["zustandspraeparation"])
A("mps_adaptiv2024", "2404.16083", None, 2024, "(konstante Tiefe mit adaptiven Schaltungen)", None, "Titel/Auszug.", "Datenladen", "Auszug.", "nur Titel", ["zustandspraeparation"])
A("boosari_walsh2026", "2609.28760", "Boosari", 2026, "Walsh-Transform Realization of Dense-to-Sparse Quantum State Preparation", None,
  "Daten in den Walsh-Raum, nur groesste Koeffizienten laden, danach eine Hadamard-Lage ohne CNOT zurueck.", "Datenladen (Walsh-Raum), I-005/I-036",
  "Walsh-Raum als Laderaum ist NICHT neu; nur die Kopplung mit Magie-Budget/Clifford-Orbit-Suche bleibt.", "Auszug", ["zustandspraeparation", "hadamard-walsh", "approximatives-laden"])
A("walsh_2307_08384", "2307.08384", None, None, "(Walsh-Raum-Laden; in 03_datenladen neben Boosari verlinkt, moeglicherweise Zylberman-Debbasch - Zuordnung ungeprueft)", None,
  "Walsh-Reihen fuer Zustandspraeparation (laut Zusammenhang).", "Datenladen (Walsh-Raum)", "Walsh-Raum als Laderaum ist nicht neu.", "nur Titel", ["zustandspraeparation", "hadamard-walsh"])
A("stab_qram2025", "2509.26494", "Li et al.", 2025, "Stab-QRAM", None, "Clifford-only Orakel fuer affine Boolesche Daten ueber F2, ancillafrei, T-Zahl 0.", "Datenladen, I-005", "Auszug.", "Auszug", ["qram", "clifford-orakel"])
A("cmps2024", "2412.17209", None, 2024, "Clifford-augmentierte MPS", None, "Cliffords zur Verschraenkungsreduktion.", "I-036-v2, Datenladen", "Autoren nicht geprueft.", "Auszug", ["tensornetz", "clifford-simulation"])
A("jaques_rattew_qram", "2305.10310", "Jaques, Rattew", 2025, "QRAM: A Survey and Critique", "Quantum 9, 1922 (2025)", "Vorteile schrumpfen, wenn Steuerhardware und klassische Parallelitaet mitgerechnet werden.", "Datenladen", "Auszug.", "Auszug", ["qram"])
A("amplitude_vs_winkel2024", "2410.09121", None, 2024, "(Vergleich Amplituden- vs. Winkelkodierung auf MNIST)", None, "Amplitudenkodierung oft besser bei weniger Qubits (0,891 vs 0,780 binaer), aber tiefere Schaltungen.", "Datenladen", "Auszug.", "Auszug", ["datenkodierung", "amplitudenkodierung"])
A("frqi_neqr_2025", "2507.22039", None, 2025, "(FRQI/NEQR-Vergleich fuer Klassifikation)", None, "FRQI (Le et al.), NEQR (Zhang et al. 2013).", "Datenladen", "Auszug.", "Auszug", ["datenkodierung"])
A("amplitude_approx_flach2021", "2103.13211", None, 2021, "(Approximative Amplitudenkodierung in flachen parametrisierten Schaltungen)", None, "Alternative zu exakter Amplitudenkodierung.", "Datenladen, Hardware", "Nicht geprueft.", "nur Titel", ["amplitudenkodierung", "approximatives-laden"])
A("kodierung_uebersicht2026", "2606.05387", None, 2026, "(Merkmalskodierung Uebersicht)", None, "Mottonen-artig ca. 980 CNOT; Untergrenze ca. 123; ca. 510 CNOT bei D=256 mit Fidelity ca. 0,21 bei 3e-3.", "Hardware", "Auszug (Umfrage).", "Auszug", ["amplitudenkodierung", "zustandspraeparation"])
A("shot_kodierung2026", "2604.06135", None, 2026, "(Shot-basierte Kodierung)", None, "Alternative Kodierung.", "Hardware", "Nicht geprueft.", "nur Titel", ["datenkodierung"])
A("born_nichtstab2026", "2609.32025", None, 2026, "(Born-Maschinen und Nichtstabilitaet)", None, "Treffer, nicht gelesen.", "Hardware/Magie", "Nicht gelesen.", "nur Titel", ["born-auslese", "nichtstabilizerness-qml"])
A("cdr2021", "2005.10189", "Czarnik, Arrasmith, Coles, Cincio", 2021, "Error mitigation with Clifford quantum-circuit data (CDR)", "Quantum 2021 (Titel aus Wissen)", "Regressionsmodell auf Clifford-nahen Trainingsschaltungen fuer Fehlerminderung.", "Hardware (C-hardware)", "Clifford-NAH fuer nicht-Clifford-Ziel; Klassifikator + CDR nicht gefunden.", "Auszug", ["fehlerminderung", "clifford-naehe"])
A("cdr_extrapolation2025", "2511.03556", None, 2025, "(CDR mit Non-Clifford-Extrapolation und Energy Sampling)", None, "Erweiterung von CDR.", "Hardware", "Auszug.", "Auszug", ["fehlerminderung"])
A("clapton2024", "2406.15721", None, 2024, "Clapton", None, "Clifford-unterstuetzte Problemtransformation fuer VQAs.", "Hardware", "Clifford als Initialisierung/Rauschmodell.", "Auszug", ["clifford-initialisierung", "fehlerminderung"])
A("clifford_twirling2024", "2412.01311", None, 2024, "(Clifford-Twirling / Pauli-Fehlerpropagation)", None, "Siehe Hardware-Recherche.", "Hardware", "Auszug.", "Auszug", ["fehlerminderung"])
A("cafqa_ion2024", "2408.06482", None, 2024, "(CAFQA auf Ionenfalle)", None, "CAFQA auf Ionenfalle demonstriert.", "Hardware", "Auszug.", "Auszug", ["clifford-initialisierung"])
A("mckay2016zgates", "1612.00858", "McKay et al.", 2016, "Efficient Z-Gates for Quantum Computing", None, "Rz auf IBM/Transmon-Hardware virtuell (Phasenverschiebung, Dauer null).", "Hardware", "Belegt (Auszug).", "Abstract", ["hardware-rz-virtuell"])
A("gpu_sim2025", "2509.04955", None, 2025, "(GPU-Simulation: cuQuantum, PennyLane-Lightning-GPU u. a.)", None, "Siehe LABORBUCH.", "Simulation", "Auszug.", "nur Titel", ["simulation-gpu"])

# ---------------------------------------------------------------- QAS, Rechenaufwand
A("lu2023qasbench", None, "Lu et al.", 2023, "QAS-Bench", "ICML 2023 (PMLR 202)", "Vergleicht Brute Force, SA, GA, RL, differenzierbare Suche; SA skaliert schwach.", "I-005, I-036", "Auszug.", "Auszug", ["architektursuche", "simulated-annealing"])
A("martyniuk2024qas", "2406.06210", "Martyniuk et al.", 2024, "Quantum Architecture Search: A Survey", None, "Survey.", "I-005", "Auszug.", "Auszug", ["architektursuche"])
A("elivagar2024", "2401.09393", None, 2024, "Elivagar", None, "Effiziente Schaltungssuche fuer Klassifikation.", "I-005", "Auszug.", "Auszug", ["architektursuche"])
A("hadamard_muster_mnist2024", "2407.12506", None, 2024, "(Klassifikation aus Hadamard-Basis-Messungen)", None, "MNIST/Fashion aus 64 Hadamard-Mustern: klassisch ca. 96/84 %, QNN 95/81 %.", "I-036", "Zahlen ungeprueft.", "Auszug", ["hadamard-walsh", "qml-bilder"])
A("ncc_phase_2022", "2208.07851", None, 2022, "Lernen von Phasenzustaenden", None, "Mathematik/Lernen von Phasenzustaenden.", "I-036-v3", "Quadratische Form dort Darstellung bzw. Lernziel.", "Auszug", ["graphzustaende", "clifford-quadratform"])
A("stab_lernen_2609_10974", "2609.10974", None, 2026, "(Stabilizer-Lernen)", None, "Stabilizer-Lernen.", "I-036-v3", "Quadratische Form als Lernziel.", "Auszug", ["clifford-quadratform"])
A("stab_lernen_2607_02444", "2607.02444", None, 2026, "(Stabilizer-Lernen)", None, "Stabilizer-Lernen.", "I-036-v3", "Quadratische Form als Lernziel.", "Auszug", ["clifford-quadratform"])
A("materialisierung2026", "2604.15405", None, 2026, "(Materialisierung, Stabilizer)", None, "Materialisierung.", "I-036-v3", "Auszug.", "Auszug", ["clifford-quadratform"])
A("single_photon_cs2026", "2604.25480", None, 2026, "Quantum Compressed Sensing Enables Image Classification with a Single Photon", None,
  "Gelernte Phasenmaske (SLM) + Hadamard-artige Messung zur Bildklassifikation.", "I-036-v3 (naechster Nachbar)", "Optisch und kontinuierlich, nicht diskret-Clifford, kein Rang; vor der Arbeit lesen.", "Auszug", ["hadamard-walsh", "phasenmaske", "schusszahl"])
A("i036_v2_html", "2408.03351", None, 2024, "(Quelle der Neuheitspruefung I-036-v2)", None, "Titel nicht genannt.", "I-036-v2", "Nur als Quelle gelistet.", "nur Titel", ["clifford-simulation"])
A("i036_v2_pdf", "2303.15665", None, 2023, "(Quelle der Neuheitspruefung I-036-v2)", None, "Titel nicht genannt.", "I-036-v2", "Nur als Quelle gelistet.", "nur Titel", ["clifford-simulation"])
A("i036_v2_2605", "2605.23138", None, 2026, "(Quelle der Neuheitspruefung I-036-v2; CRiSP 2026 evtl. dieselbe)", None, "Clifford-Initialisierung von VQAs (PRA 111, 062413, 2025; CRiSP 2026) - Zuordnung ungeklaert.", "I-036-v2", "Clifford als Start.", "Auszug", ["clifford-initialisierung"])
A("i036_v2_2608", "2608.01653", None, 2026, "(Quelle der Neuheitspruefung I-036-v2)", None, "Titel nicht genannt.", "I-036-v2", "Nur als Quelle gelistet.", "nur Titel", ["clifford-simulation"])

# ---------------------------------------------------------------- Parametereffizienz / Skalierung / Adapter / Sprache
A("chen2015hashednets", "1504.04788", "Chen et al.", 2015, "HashedNets", None, "Bei 1/64-Kompression 1,99 % Fehler auf MNIST vs. 2,69 % bei gleich grossen Standardnetzen.", "Parametereffizienz (Zaehlfrage)", "Die Hashfunktion zaehlt dort als frei.", "Auszug", ["parametereffizienz", "kompression"])
A("courbariaux2016", "1602.02830", None, 2016, "BinaryConnect / BNN", None, "BinaryConnect 98,82 %, BNN 98,60 % auf MNIST.", "Parametereffizienz", "Spart Bit pro Gewicht, nicht Gewichtsanzahl.", "Auszug", ["quantisierung-ternaer", "parametereffizienz"])
A("twn2016", "1605.04711", None, 2016, "Ternary Weight Networks", None, "TWN 99,35 % auf MNIST.", "Parametereffizienz, T-ternaer", "Auszug.", "Auszug", ["quantisierung-ternaer", "parametereffizienz"])
A("blier2018", "1802.07044", "Blier, Ollivier", 2018, "The Description Length of Deep Learning Models", "NeurIPS 2018", "Beste prequentielle Codelaenge fuer MNIST 4,10 kbit (Compression-Ratio 0,021).", "Bit-Budget-Pareto (05_parametereffizienz 4.1)", "Parameterunabhaengige Vergleichsgroesse.", "Auszug", ["parametereffizienz", "mdl"])
A("frankle2019lottery", "1803.03635", "Frankle, Carbin", 2019, "The Lottery Ticket Hypothesis", "ICLR 2019", "LeNet-300-100 auf MNIST mit 1,8 % der Gewichte ca. 97 %.", "Parametereffizienz", "Topologie (Indexbits) wird meist nicht mitgezaehlt.", "Auszug", ["parametereffizienz", "pruning-klassisch"])
A("li2018intrinsic", "1804.08838", "Li, Farkhoor, Liu, Yosinski", 2018, "Measuring the Intrinsic Dimension of Objective Landscapes", "ICLR 2018", "MLP 784-200-200-10 erreicht 90 % mit d_int ca. 750.", "Parametereffizienz", "Nur Suchauszug.", "Auszug", ["parametereffizienz", "intrinsische-dimension"])
A("aghajanyan2021", "2012.13255", "Aghajanyan et al.", 2021, "Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning", None, "Hunderte bis Tausende; groessere Modelle niedriger.", "Parametereffizienz, Adapter", "Auszug.", "Auszug", ["parametereffizienz", "intrinsische-dimension", "adapter-peft"])
A("tsetlin_fuzzy2023", "2301.08190", None, 2023, "Fuzzy-Pattern-Tsetlin-Maschine", None, "98,56 % auf MNIST mit 20 Klauseln.", "Bit-Budget-Vergleich", "Klassische Bit-Zaehlweise.", "Auszug", ["parametereffizienz", "tsetlin"])
A("tsetlin_2025", "2508.08350", None, 2025, "(Tsetlin-Maschine, Literale/Klausel mit Pruning)", None, "Literale/Klausel < 5-13 mit Pruning.", "Bit-Budget-Vergleich", "Anderes Papier, Auszug.", "Auszug", ["parametereffizienz", "tsetlin"])
A("hoffmann2022chinchilla", "2203.15556", "Hoffmann et al.", 2022, "Training Compute-Optimal Large Language Models (Chinchilla)", None, "Ueber 400 Modelle; Modellgroesse und Tokenzahl gleich skalieren.", "Skalierung (T-006)", "Nur Auszug.", "Auszug", ["skalierungsgesetze"])
A("besiroglu2024chinchilla_repl", "2404.10102", "Besiroglu et al.", 2024, "Chinchilla Scaling: A replication attempt", None, "Drei Probleme am Fit: zu enge Konfidenzintervalle, Optimierer vor Konvergenz gestoppt, gerundete Parameter.", "Skalierung (Fits fragil)", "Lehre: Fits an wenigen Punkten fragil.", "Auszug", ["skalierungsgesetze"])
A("caballero2022bnsl", "2210.14891", "Caballero et al.", 2022, "Broken Neural Scaling Laws", None, "Gebrochenes Potenzgesetz modelliert Knicke, Double Descent.", "Skalierung", "Auszug.", "Auszug", ["skalierungsgesetze"])
A("krona2022", "2212.10650", "Edalati et al.", 2022, "KronA", None, "Kronecker-Adapter.", "T-006 (QIRE-Kronecker-Drehung), Adapter", "Direkter klassischer Konkurrent zur QIRE-Kronecker-Drehung mit log2(Breite) Winkeln.", "Auszug", ["adapter-peft", "kronecker", "quanten-peft"])
A("kronlora2025", "2508.01961", None, 2025, "Kron-LoRA / LoKr", None, "Bis 4x weniger Parameter als LoRA bei aehnlicher Ausdrucksstaerke.", "Adapter", "Auszug.", "Auszug", ["adapter-peft", "kronecker"])
A("boft2023", "2311.06243", "Liu et al.", 2023, "BOFT (Orthogonal Butterfly Fine-Tuning)", None, "Orthogonale Butterfly-Faktorisierung, O(d log d) Parameter; schlaegt LoRA/OFT bei NLU und Mathe.", "T-006, Adapter", "Naechste klassische Verwandte des QIRE-Adapters (d log d statt log d Parameter).", "Auszug", ["adapter-peft", "butterfly", "unitaer"])
A("oft2023", "2306.07280", None, 2023, "OFT (Orthogonal Finetuning)", None, "ADE20K: r=2/4/8/16 -> mIoU 27,18/27,06/24,09/21,0; Saettigung bei Orthogonalbloecken.", "T-006 (Lagen-Saettigung)", "Volltext: kein Exponent.", "Volltext", ["adapter-peft", "unitaer"])
A("quantum_peft2025", "2503.05431", None, 2025, "Quantum-PEFT", None, "Pauli-Parametrisierung, Parameterzahl logarithmisch in der Dimension, Rang voll; Saettigung ab L=3.", "T-006, QIRE-Adapter", "Engste Konkurrenz/Vorarbeit zum QIRE-Adapter; Born-Quadrat-Alleinstellung widerlegt, Alleinstellung ueber Messung/Kontrollen.", "Auszug", ["adapter-peft", "quanten-peft", "born-auslese"])
A("quanta2024", "2406.00132", None, 2024, "QuanTA", "NeurIPS 2024", "Quantenschaltkreis-inspirierte Tensoren, hochrangig.", "T-006", "Engste Konkurrenz/Vorarbeit zum QIRE-Adapter.", "Auszug", ["adapter-peft", "quanten-peft"])
A("quic2025", "2502.06916", None, 2025, "QuIC", None, "< 0,02 % Speicher.", "T-006", "Engste Konkurrenz/Vorarbeit.", "Auszug", ["adapter-peft", "quanten-peft"])
A("zhang2024scaling_peft", "2402.17193", "Zhang u. a.", 2024, "When Scaling Meets LLM Finetuning", None, "Multiplikatives Gesetz; PEFT-Exponenten winzig (|alpha| << 1e-2): Skalieren der PEFT-Parameter ineffektiv.", "T-006 (sqrt(L)-Gesetz)", "Volltext.", "Volltext", ["adapter-peft", "skalierungsgesetze"])
A("rslora2023", "2312.03732", None, 2023, "rsLoRA", None, "Skalenfaktor alpha/sqrt(r) statt alpha/r stabilisiert hoehere Raenge.", "T-006", "Auszug.", "Auszug", ["adapter-peft", "skalierungsgesetze"])
A("lora_miub2025", "2501.03152", None, 2025, "MIUB-Skalierungsgesetz fuer LoRA", None, "Im PDF nur Zusammenfassung, keine Exponentenzahl.", "T-006", "Auszug.", "Auszug", ["adapter-peft", "skalierungsgesetze"])
A("finetuning_gesetze2025", "2512.14237", None, 2025, "(zitiert Zhang et al. 2024: L(D) = A/D^lambda + E fuer LoRA)", None, "Fine-Tuning-Gesetze.", "T-006", "Auszug.", "Auszug", ["skalierungsgesetze", "adapter-peft"])
A("scaling_hybrid_qnn2026", "2604.06007", "Vyskubov et al.", 2026, "Scaling Laws for Hybrid QNNs", None, "Mehr Qubits verbessert meist, mehr Quantenlagen nicht zuverlaessig.", "T-005/T-006", "Gegenpunkt zu T-005.", "Auszug", ["skalierungsgesetze", "qml"])
A("ohno2026lie_scaling", "2608.20603", "Ohno", 2026, "Scaling Behavior of PQCs, Lie-algebraic", None, "DLA-Dimension und Observablen-Orbit saettigen schnell mit der Parameterzahl.", "T-006 / v5", "Effektive Dimension statt nominale Parameter als Skalierungsachse.", "Auszug", ["skalierungsgesetze", "lie-algebra"])
A("rydberggpt2026", "2609.20912", None, 2026, "Do Quantum Models Scale Like LLMs? (RydbergGPT)", None, "Transformer auf Rydberg-Messdaten; Potenzgesetz nahe kritischem Punkt.", "T-006", "Transformer auf Quantendaten, nicht Quantenmodell.", "Auszug", ["skalierungsgesetze"])
A("rydberggpt_methode2024", "2405.21052", None, 2024, "RydbergGPT", None, "Transformer auf Rydberg-Atomen.", "T-006", "Auszug.", "Auszug", ["skalierungsgesetze"])
A("sre_qubitgrenze_2601_07824", "2601.07824", None, 2026, "(SRE nur bis ca. 15 Qubits direkt berechenbar)", None, "Hessematrix waechst mit T-Count, Saettigung bei ca. 10 (ungeklaert).", "Magie-Messung", "Nicht verifiziert.", "Auszug", ["sre", "skalierungsgesetze"])
A("natural_quantization2025", "2503.15482", None, 2025, "Natural Quantization of NN", None, "Randtreffer.", "T-ternaer", "Randtreffer.", "nur Titel", ["quantisierung-ternaer"])
A("matryoshka_quant2025", "2502.06786", None, 2025, "Matryoshka Quantization", None, "IDEEN.md: Richardson auf die Logits.", "IDEEN", "Nur Verweis.", "nur Titel", ["quantisierung-ternaer"])
A("polarquant2026", "2603.29078", None, 2026, "PolarQuant", None, "IDEEN.md.", "IDEEN", "Nur Verweis.", "nur Titel", ["quantisierung-ternaer"])
A("quarot2024", "2404.00456", "Ashkboos, S. et al.", 2024, "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs", "NeurIPS 2024", "Rotation vor Quantisierung.", "T-ternaer", "Aus 11_hardware_effizienz_klassisch (mit [?]).", "nur Titel", ["quantisierung-ternaer", "hadamard-walsh"])
A("spinquant2024", "2405.16406", "Liu, Z. et al.", 2024, "SpinQuant: LLM Quantization with Learned Rotations", "ICLR 2025", "Gelernte Rotationen.", "T-ternaer", "Aus 11_hardware_effizienz_klassisch (mit [?]).", "nur Titel", ["quantisierung-ternaer"])
A("fastfood_variants_dummy", None, None, None, "(keine Eintraege)", None, "-", "-", "-", "nur Titel", [])
# Entfernen des Platzhalters
_E.pop()

# TensorNetz / Quanten-Sprachmodelle
A("tensorized_embedding2019", "1901.10787", None, 2019, "Tensorized Embedding Layers", None, "WikiText-103, 3,8x Kompression, +1,3 Test-Perplexity.", "T-Linie", "Auszug.", "Auszug", ["tensornetz-kompression", "sprachmodell"])
A("tensorgpt2023", "2307.00526", None, 2023, "TensorGPT", None, "Bis 38,4x Embedding-Kompression.", "T-Linie", "Auszug.", "Auszug", ["tensornetz-kompression", "sprachmodell"])
A("tensorslm2025", "2506.13514", None, 2025, "TensorSLM", None, "Tensor-Train-Sprachmodell.", "T-Linie", "Auszug.", "Auszug", ["tensornetz-kompression", "sprachmodell"])
A("lm_tensor_trains2024", "2405.04590", None, 2024, "Language Modeling Using Tensor Trains", None, "TT-Sprachmodell, Details unklar.", "T-Linie", "Auszug.", "Auszug", ["tensornetz-kompression", "sprachmodell"])
A("compactifai2024", "2401.14109", None, 2024, "CompactifAI", "Multiverse", "MPO-Zerlegung; LLaMA-2 7B auf 30 % der Groesse, > 90 % Genauigkeit (Firmenangaben teils Marketing).", "T-Linie", "Auszug.", "Auszug", ["tensornetz-kompression", "sprachmodell"])
A("lambeq2021", "2110.04236", None, 2021, "lambeq", "Quantinuum", "Python-Bibliothek, Saetze (DisCoCat) -> Quantenschaltungen.", "Quanten-NLP", "Auszug.", "Auszug", ["quanten-nlp"])
A("lambeq_gen2_2025", "2505.13208", None, 2025, "Efficient Generation of Parameterised Quantum Circuits from Large Texts", None, "lambeq Gen II, Text-Ebene.", "Quanten-NLP", "Auszug.", "Auszug", ["quanten-nlp"])
A("compositional_text2024", "2408.06061", None, 2024, "Quantum Algorithms for Compositional Text Processing", None, "Begleitpapier.", "Quanten-NLP", "Nur Titel gesehen.", "nur Titel", ["quanten-nlp"])
A("quixer2024", "2406.04305", "Khatri, Matos, Coopmans, Clark", 2024, "Quixer", "Quantinuum", "Token-Superposition per LCU + QSVT; Penn Treebank; verglichen mit LSTM/Transformer/FNet.", "T-Linie, Born als Attention", "Naechste Naehe zu 'Born-Regel als Attention'.", "Auszug", ["quanten-nlp", "sprachmodell", "born-auslese"])
A("duneau2024", "2409.08777", "Duneau et al.", 2024, "Scalable and interpretable QNLP: an implementation on trapped ions", None, "QDisCoCirc, Fragebeantwortung auf handgebauten Spielzeugdaten auf Quantinuum H1-1.", "Quanten-NLP", "Auszug.", "Auszug", ["quanten-nlp"])
A("qpa2025", "2410.09846", None, 2025, "QPA - Quantum Parameter Adaptation", "ICLR 2025", "QNN erzeugt LoRA/DoRA-Gewichte ueber klassischen MLP; GPT-2: 52,06 % der LoRA-Parameter (+0,75 %); Inferenz klassisch.", "T-006", "Nahe: Qubit-Zahl log2 m, aber Parameter ueber MLP.", "Auszug", ["adapter-peft", "quanten-peft", "quanten-nlp"])
A("qtha2025", "2503.12790", None, 2025, "QTHA - Quantum-Enhanced LLM Efficient Fine Tuning", None, "-76 % trainierbare Parameter gegenueber LoRA; Simulation unklar.", "T-006", "Auszug.", "Auszug", ["adapter-peft", "quanten-peft"])
A("quantum_llm_ft2025", "2504.08732", "Kim, Mei, Girotto, Yamada, Roetteler", 2025, "Quantum LLM Fine-Tuning", None, "Satz-Transformer + VQC-Kopf, bis +3,14 % Genauigkeit.", "T-Linie", "Klein.", "Auszug", ["adapter-peft", "quanten-nlp"])
A("hyquT2025", "2511.10653", "Kong", 2025, "Hybrid Quantum Transformer (HyQuT)", None, "VQCs im Transformer bei 8M/150M Parametern; 10 Qubits/80 Gatter ersetzen ca. 10 % der Parameter.", "T-Linie", "Simulation unklar.", "Auszug", ["quanten-nlp", "adapter-peft"])
A("hyperq2026", "2609.24657", "Wang et al. (Montreal/Mila)", 2026, "HyperQ - Circuit Hypernetworks", None, "IQP-Schaltungen exakt klassisch auswertbar; 1,1-Mrd.-LM, 64 Qubits +4,71 ggue. Backbone, +3,67 ggue. LoRA.", "T-006", "Naechster Verwandter zu Clifford/diskret im LLM-Adapter.", "Auszug", ["adapter-peft", "quanten-nlp", "klassische-simulierbarkeit"])
A("quantum_self_attention2026", "2603.03318", None, 2026, "Quantum-Inspired Self-Attention in a LLM", None, "Nur Titel.", "T-Linie", "Born als Attention evtl. schon angelegt.", "nur Titel", ["quanten-nlp", "born-auslese"])
A("quantum_attention_vit2024", "2411.13520", None, 2024, "Quantum Attention for ViT in HEP", None, "Nur Titel.", "T-Linie", "Nur Titel.", "nur Titel", ["quanten-nlp"])
A("qattention_survey2025", "2504.03192", None, 2025, "(Survey Quanten-Attention)", None, "Survey.", "T-Linie", "Nur Titel.", "nur Titel", ["quanten-nlp"])
A("qpsan2026", "2605.25365", None, 2026, "QPSAN (Bild)", None, "Nur Titel.", "T-Linie", "Nur Titel.", "nur Titel", ["quanten-nlp"])
A("tn_review_2023", "2304.13539", None, 2023, "Tensor Decomposition for Model Reduction in Neural Networks: A Review", None, "Review (literature card tensor_networks).", "A/sources", "Literaturkarte.", "nur Titel", ["tensornetz-kompression"])
A("han2016deepcompression", "1510.00149", "Han et al.", 2016, "Deep Compression: ... Pruning, Trained Quantization and Huffman Coding", "ICLR 2016", "Pruning + Quantisierung + Huffman.", "A/sources (pruning)", "Literaturkarte.", "Auszug", ["pruning-klassisch", "quantisierung-ternaer"])
A("hyperband2018", "1603.06560", "Li et al.", 2018, "Hyperband", "JMLR 2018", "Bandit-basierte Hyperparametersuche.", "A/sources (hyperband)", "Literaturkarte.", "Auszug", ["hyperparametersuche"])
A("moe2017", "1701.06538", "Shazeer et al.", 2017, "The Sparsely-Gated Mixture-of-Experts Layer", None, "MoE-Schicht.", "A/sources (mixture_of_experts)", "Literaturkarte.", "Auszug", ["mixture-of-experts"])
A("farhi2014qaoa", "1411.4028", "Farhi et al.", 2014, "A Quantum Approximate Optimization Algorithm", None, "QAOA.", "A/sources (qaoa_qubo)", "Literaturkarte.", "Auszug", ["qaoa"])
A("eat2023", "2307.00368", None, 2023, "Energy-Aware Training (EAT)", None, "Energieverbrauch von DL-Modellen senken.", "A/sources (energy_aware_training)", "Literaturkarte.", "Auszug", ["energieeffizienz"])
A("pareto_nas2018", "1808.09830", None, 2018, "Pareto-Optimal Device-Aware Neural Architectures", None, "Pareto-Optimierung.", "A/sources (pareto_optimization)", "Literaturkarte.", "Auszug", ["pareto", "architektursuche"])

# Graphzustaende / MBQC
A("mbqml2024", "2405.08319", None, 2024, "Measurement-based quantum machine learning", None, "MBQC-QML.", "Graphzustaende (09)", "Auszug.", "Auszug", ["graphzustaende", "mbqc"])
A("mbqcnn2024", "2412.08207", None, 2024, "Measurement-based quantum CNN", None, "Deep Learning durch Messung.", "Graphzustaende (09)", "Auszug.", "Auszug", ["graphzustaende", "mbqc"])
A("resource_kernel2025", "2507.03689", None, 2025, "A Resource Efficient Quantum Kernel", None, "Titel passt zu Graphzustands-Kernel; nur Snippet.", "Graphzustaende (09)", "Nicht gelesen.", "nur Titel", ["graphzustaende"])
A("graph_0812_4625", "0812.4625", None, 2008, "(Graphzustaende; Titel nicht genannt)", None, "Quelle in 09_graphzustaende.", "Graphzustaende (09)", "Titel fehlt.", "nur Titel", ["graphzustaende"])
A("magic_robustness_1807_10296", "1807.10296", None, 2018, "(Robustheit der Magie / Mana / Stabilizer-Polytop; Zuordnung unklar)", None, "Howard & Campbell 2017; Veitch et al.; Heinrich & Gross 2019 - ar5iv-Link nennt 1807.10296.", "Magie-Ressourcentheorie", "Zuordnung zu einer der drei Arbeiten ungeklaert.", "Auszug", ["magie-mass", "ressourcentheorie"])
A("ref_2504_10595", "2504.10595", None, 2025, "(in der Recherche in der Naehe von Holmes-Matsuura genannt)", None, "Siehe 03_datenladen.", "Datenladen", "Nicht zuordenbar.", "nur Titel", ["zustandspraeparation"])
A("ref_1905_01426", "1905.01426", None, 2019, "(in der Naehe von Stoudenmire&Schwab genannt)", None, "Siehe 05_parametereffizienz.", "Parametereffizienz", "Nicht zuordenbar.", "nur Titel", ["tensornetz"])
A("redteam_2608_15617", "2608.15617", None, 2026, "(in 10_red_team bei Benchmarking genannt)", None, "Siehe 10_red_team 2.2.", "Red Team", "Nicht zuordenbar.", "nur Titel", ["benchmark-qml"])
A("redteam_2604_18837", "2604.18837", None, 2026, "(in 10_red_team bei Benchmarking genannt)", None, "Siehe 10_red_team 2.2.", "Red Team", "Nicht zuordenbar.", "nur Titel", ["benchmark-qml"])
A("redteam_2304_04932", "2304.04932", None, 2023, "(in 10_red_team bei Dequantisierung genannt)", None, "Siehe 10_red_team 2.6.", "Red Team", "Nicht zuordenbar.", "nur Titel", ["dequantisierung"])
A("redteam_2111_09079", "2111.09079", "Gharibian, Le Gall", 2021, "Dequantizing the Quantum Singular Value Transformation: Hardness and Applications to Quantum Chemistry and the Quantum PCP Conjecture", "SIAM J. Comput. 52(4) (2023)", "Siehe 10_red_team 2.6.", "Red Team", "Nicht zuordenbar.", "nur Titel", ["dequantisierung"])
A("redteam_2508_00230", "2508.00230", None, 2025, "(in 10_red_team 2.8 genannt)", None, "Siehe 10_red_team 2.8.", "Red Team", "Nicht zuordenbar.", "nur Titel", ["adapter-peft"])
A("hw_2606_21686", "2606.21686", None, 2026, "(in 08_hardware bei CDR genannt)", None, "Endlich-Schuss-Analyse CDR vs. ?", "Hardware", "Nicht zuordenbar.", "nur Titel", ["fehlerminderung"])
A("hw_2607_grosse", "2608.24891", None, 2026, "(in 01_holevo bei Schusszahl vs. Marge genannt)", None, "Siehe 01_holevo 2.3.", "Holevo", "Nicht zuordenbar.", "nur Titel", ["schusszahl"])

# ---- R5.4 (14.11.2026): fehlende Kap.-2/3-Quellen, Angaben per arXiv-API/Crossref/Verlagsseite geprueft
A("viazovska2017", "1603.04246", "Viazovska", 2017, "The sphere packing problem in dimension 8", "Annals of Mathematics 185(3) (2017)",
  "E8-Gitter liefert die dichteste Kugelpackung in 8 Dimensionen.", "Kap. 2.4/3.3 (E8-Codebuch in QuIP#)", "Mathematische Grundlage des E8-Codebuchs.", "Abstract", ["quantisierung-ternaer"])
A("nielsenchuang2010", None, "Nielsen, Chuang", 2010, "Quantum Computation and Quantum Information (10th Anniversary Edition)", "Cambridge University Press (2010)",
  "Standardlehrbuch; Postulate der Quantenmechanik (Born-Regel), Hadamard-Gatter, Clifford-Gatter.", "Kap. 2.1/2.2 (Born-Regel, Hadamard)", "Lehrbuch, keine Neuheitsrelevanz.", "Abstract", ["born-auslese"])
A("chee2023quip", "2307.13304", "Chee, Cai, Kuleshov, De Sa", 2023, "QuIP: 2-Bit Quantization of Large Language Models With Guarantees", "NeurIPS 2023 (NeurIPS 36)",
  "Inkoharenz-Vorverarbeitung mit zufaelligen orthogonalen Matrizen vor dem Runden; erste brauchbare 2-Bit-LLM-Quantisierung.", "Kap. 2.4/3.3, I-048", "Vorlaeufer der Hadamard-Rotation vor dem Runden.", "Volltext", ["quantisierung-ternaer", "hadamard-walsh"])
A("tseng2024quipsharp", "2402.04396", "Tseng, Chee, Sun, Kuleshov, De Sa", 2024, "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks", "ICML 2024 (PMLR 235)",
  "Randomisierte Hadamard-Transformation plus E8-Gitter-Codebuch; Gruppenskalen kosten Bits.", "Kap. 2.4/3.3, I-048", "Naechster Nachbar der Rotation vor dem Runden.", "Volltext", ["quantisierung-ternaer", "hadamard-walsh"])
A("huang2022quantumadvantage", "2112.00778", "Huang, Broughton, Cotler, Chen, Li, Mohseni, Neven, Babbush, Kueng, Preskill, McClean", 2022, "Quantum advantage in learning from experiments", "Science 376(6598) (2022)",
  "Beweisbarer Vorteil beim Lernen aus Experimenten mit Quantenspeicher (Experiment auf Quantenhardware).", "Kap. 3.4 (Abgrenzung)", "Aussage ueber echte Quantenhardware, nicht ueber QIRE.", "Auszug", ["quantenvorteil", "dequantisierung"])
# ---------------------------------------------------------------- Stapel 15.11.2026: Repo-Verweise, Metadaten per arXiv-API (nicht gelesen)
A("mikolov2013distributed", "1310.4546", "Mikolov, Sutskever, Chen, Corrado, Dean", 2013, "Distributed Representations of Words and Phrases and their Compositionality", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:110", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("mehta2014exact", "1410.3831", "Mehta, Schwab", 2014, "An exact mapping between the Variational Renormalization Group and Deep Learning", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/LABORBUCH.md:1875", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("mouret2015illuminating", "1504.04909", "Mouret, Clune", 2015, "Illuminating search spaces by mapping elites", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kreativforschung.md:193", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("novikov2015tensorizing", "1509.06569", "Novikov, Podoprikhin, Osokin, Vetrov", 2015, "Tensorizing Neural Networks", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/LABORBUCH.md:1832", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("choromanski2016recycling", "1605.09049", "Choromanski, Sindhwani", 2016, "Recycling Randomness with Structure for Sublinear time Kernel Expansions", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:35", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("tang2018quantum", "1811.00414", "Tang", 2018, "Quantum principal component analysis only achieves an exponential speedup because of its state preparation assumptions", "Phys. Rev. Lett. 127, 060503 (2021); doi:10.1103/PhysRevLett.127.060503",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_grenzen.md:76", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("cheung2019superposition", "1902.05522", "Cheung, Terekhov, Chen, Agrawal, Olshausen", 2019, "Superposition of many models into one", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:103", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("can2019kerdock", "1904.07842", "Can, Rengaswamy, Calderbank, Pfister", 2019, "Kerdock Codes Determine Unitary 2-Designs", "IEEE Trans. Inf. Theory, vol. 66, no. 10, pp. 6104 - 6120 (2020); doi:10.1109/TIT.2020.3015683",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:10", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("ma2019tensorized", "1906.09777", "Ma, Zhang, Zhang, Duan, Hou, Song, Zhou", 2019, "A Tensorized Transformer for Language Modeling", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/LABORBUCH.md:1832", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("lan2019albert", "1909.11942", "Lan, Chen, Goodman, Gimpel, Sharma, Soricut", 2019, "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:101", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chen2019symplectic", "1909.13334", "Chen, Zhang, Arjovsky, Bottou", 2019, "Symplectic Recurrent Neural Networks", "8th International Conference on Learning Representations (ICLR 2020)",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w10_bericht.md:108", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("rusch2019constructing", "1911.05035", "Rusch, Pearson, Zygalakis", 2019, "Constructing Gradient Controllable Recurrent Neural Networks Using Hamiltonian Dynamics", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w10_bericht.md:43", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("frankle2020training", "2003.00152", "Frankle, Schwab, Morcos", 2020, "Training BatchNorm and Only BatchNorm: On the Expressive Power of Random Features in CNNs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:113", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wolter2020neural", "2004.09569", "Wolter, Lin, Yao", 2020, "Neural network compression via learnable wavelet transforms", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle2/k4_ideen.md:9", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("stutz2020bit", "2006.13977", "Stutz, Chandramoorthy, Hein, Schiele", 2020, "Bit Error Robustness for Energy-Efficient DNN Accelerators", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:9", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wortsman2020supermasks", "2006.14769", "Wortsman, Ramanujan, Liu, Kembhavi, Rastegari, Yosinski, Farhadi", 2020, "Supermasks in Superposition", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:104", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("gonzalez2021learning", "2102.04394", "González, Gallego, Toledo-Cortés, Vargas-Calderón", 2021, "Learning with Density Matrices and Random Features", "Quantum Mach. Intell. 4, 23 (2022); doi:10.1007/s42484-022-00079-9",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w10_bericht.md:115", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("stutz2021random", "2104.08323", "Stutz, Chandramoorthy, Hein, Schiele", 2021, "Random and Adversarial Bit Error Robustness: Energy-Efficient and Secure DNN Accelerators", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:9", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("dettmers20218", "2110.02861", "Dettmers, Lewis, Shleifer, Zettlemoyer", 2021, "8-bit Optimizers via Block-wise Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:106", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("fan2021expressivity", "2110.06081", "Fan, Li, Wang, Lai, Wang", 2021, "On Expressivity and Trainability of Quadratic Networks", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f1_bericht.md:64", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("nooralinejad2022pranc", "2206.08464", "Nooralinejad, Abbasi, Koohpayegani, Meibodi, Khan, Kolouri, Pirsiavash", 2022, "PRANC: Pseudo RAndom Networks for Compacting deep models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:74", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("orvieto2023resurrecting", "2303.06349", "Orvieto, Smith, Gu, Fernando, Gulcehre, Pascanu, De", 2023, "Resurrecting Recurrent Neural Networks for Long Sequences", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:88", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2023lora", "2308.03303", "Zhang, Zhang, Shi, Chu, Li", 2023, "LoRA-FA: Efficient and Effective Low Rank Representation Fine-tuning", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:105", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kim2023token", "2308.06744", "Kim, Lee, Lee, Hong, Chang, Sung, Choi", 2023, "Token-Scaled Logit Distillation for Ternary Weight Generative Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:244", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("li2023memory", "2309.01507", "Li, Chen, Zhu", 2023, "Memory Efficient Optimizers with 4-bit States", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:107", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kim2023mixture", "2310.02410", "Kim, Fahim, Awadalla", 2023, "Mixture of Quantized Experts (MoQE): Complementary Effect of Low-bit Quantization and Robustness", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:336", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("koohpayegani2023nola", "2310.02556", "Koohpayegani, Navaneet, Nooralinejad, Kolouri, Pirsiavash", 2023, "NOLA: Compressing LoRA using Linear Combination of Random Basis", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:75", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("mirzadeh2023relu", "2310.04564", "Mirzadeh, Alizadeh, Mehta, Mundo, Tuzel, Samei, Rastegari, Farajtabar", 2023, "ReLU Strikes Back: Exploiting Activation Sparsity in Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:36", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kopiczko2023vera", "2310.11454", "Kopiczko, Blankevoort, Asano", 2023, "VeRA: Vector-based Random Matrix Adaptation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kombinator.md:90", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2023deja", "2310.17157", "Liu, Wang, Dao, Zhou, Yuan, Song, Shrivastava, Zhang et al.", 2023, "Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time", "Proceedings of the 40th International Conference on Machine Learning, 2023, 919",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:111", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("hou2023sequential", "2311.05050", "Hou, Li, You", 2023, "Sequential learning on a Tensor Network Born machine with Trainable Token Embedding", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w8_bericht.md:158", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("gu2023mamba", "2312.00752", "Gu, Dao", 2023, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:89", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("egiazarian2024extreme", "2401.06118", "Egiazarian, Panferov, Kuznedelev, Frantar, Babenko, Alistarh", 2024, "Extreme Compression of Large Language Models via Additive Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:96", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("li2024eagle", "2401.15077", "Li, Wei, Zhang, Zhang", 2024, "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:100", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2024kivi", "2402.02750", "Liu, Yuan, Jin, Zhong, Xu, Braverman, Chen, Hu", 2024, "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache", "ICML 2024",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:98", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("du2024bitdistiller", "2402.10631", "Du, Zhang, Cao, Guo, Cao, Chu, Xu", 2024, "BitDistiller: Unleashing the Potential of Sub-4-Bit LLMs via Self-Distillation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kombinator.md:34", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("xu2024onebit", "2402.11295", "Xu, Han, Yang, Wang, Zhu, Liu, Liu, Che", 2024, "OneBit: Towards Extremely Low-bit Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:62", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yang2024loretta", "2402.11417", "Yang, Zhou, Wong, Zhang", 2024, "LoRETTA: Low-Rank Economic Tensor-Train Adaptation for Ultra-Low-Parameter Fine-Tuning of Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w8_bericht.md:122", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chavlis2024dendrites", "2404.03708", "Chavlis, Poirazi", 2024, "Dendrites endow artificial neural networks with accurate, robust and parameter-efficient learning", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle2/k4_ideen.md:8", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("allenzhu2024physics", "2404.05405", "Allen-Zhu, Li", 2024, "Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_grenzen.md:76", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("elhoushi2024layerskip", "2404.16710", "Elhoushi, Shrivastava, Liskovich, Hosmer, Wasti, Lai, Mahmoud, Acun et al.", 2024, "LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding", "doi:10.18653/v1/2024.acl-long.681",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:332", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2024kv", "2405.03917", "Zhang, Yi, Xu, Shrivastava", 2024, "KV Cache is 1 Bit Per Channel: Efficient Large Language Model Inference with Coupled Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:67", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("velcicky2024deepncode", "2405.13891", "Velčický, Breier, Kovačević, Hou", 2024, "DeepNcode: Encoding-Based Protection against Bit-Flip Attacks on Neural Networks", "IEEE Trans. Emerg. Topics Comput., vol. 14, no. 3, pp. 1181-1196, 2026; doi:10.1109/TETC.2026.3704626",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:33", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("malinovskii2024pv", "2405.14852", "Malinovskii, Mazur, Ilin, Kuznedelev, Burlachenko, Yi, Alistarh, Richtarik", 2024, "PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:59", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chen2024ternaryllm", "2406.07177", "Chen, Li, Xu, Zhu, Li, Tian, Barsoum, Wang et al.", 2024, "TernaryLLM: Ternarized Large Language Model", "Machine Intelligence Research (2026); doi:10.1007/s11633-026-1665-6",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:243", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("tseng2024qtip", "2406.11235", "Tseng, Sun, Hou, Sa", 2024, "QTIP: Quantization with Trellises and Incoherence Processing", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:26", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("jeong2024sdq", "2406.13868", "Jeong, Tsai, Keckler, Krishna", 2024, "SDQ: Sparse Decomposed Quantization for LLM Inference", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:238", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("poeta2024benchmarking", "2406.14529", "Poeta, Giobergia, Pastor, Cerquitelli, Baralis", 2024, "A Benchmarking Study of Kolmogorov-Arnold Networks on Tabular Data", "doi:10.1109/AICT61888.2024.10740444",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:31", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wei2024t", "2407.00088", "Wei, Cao, Cao, Ma, Wang, Zhang, Yang", 2024, "T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge", "doi:10.1145/3689031.3696099",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:27", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("reinhardt2024sinekan", "2407.04149", "Reinhardt, Dinesh, Gleyzer", 2024, "SineKAN: Kolmogorov-Arnold Networks Using Sinusoidal Activation Functions", "Frontiers in Artificial Intelligence, vol. 7, 2025; doi:10.3389/frai.2024.1462952",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:92", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wang2024q", "2407.10969", "Wang, Ma, Wang, Wei", 2024, "Q-Sparse: All Large Language Models can be Fully Sparsely-Activated", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:36", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chitsaz2024exploring", "2407.11722", "Chitsaz, Fournier, Mordido, Chandar", 2024, "Exploring Quantization for Efficient Pre-Training of Transformer Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:209", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kaushal2024spectra", "2407.12327", "Kaushal, Vaidhya, Mondal, Pandey, Bhagat, Rish", 2024, "Spectra: Surprising Effectiveness of Pretraining Ternary Language Models at Scale", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:81", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yu2024kan", "2407.16674", "Yu, Yu, Wang", 2024, "KAN or MLP: A Fairer Comparison", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:31", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("anjum2024tensor", "2408.01008", "Anjum, Eren, Boureima, Alexandrov, Bhattarai", 2024, "Tensor Train Low-rank Approximation (TT-LoRA): Democratizing AI with Accelerated LLMs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w8_bericht.md:117", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("mo2024lut", "2408.06003", "Mo, Wang, Wei, Zeng, Cao, Ma, Jing, Cao et al.", 2024, "LUT Tensor Core: A Software-Hardware Co-Design for LUT-Based Low-Bit LLM Inference", "doi:10.1145/3695053.3731057",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:166", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("lu2024ai", "2408.06292", "Lu, Lu, Lange, Foerster, Clune, Ha", 2024, "The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kreativforschung.md:163", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wang2024mamba", "2408.15237", "Wang, Paliotta, May, Rush, Dao", 2024, "The Mamba in the Llama: Distilling and Accelerating Hybrid Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:51", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("si2024can", "2409.04109", "Si, Yang, Hashimoto", 2024, "Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study with 100+ NLP Researchers", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kreativforschung.md:158", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2024vptq", "2409.17066", "Liu, Wen, Wang, Ye, Zhang, Cao, Li, Yang", 2024, "VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:60", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("mozaffari2024slim", "2410.09615", "Mozaffari, Yazdanbakhsh, Dehnavi", 2024, "SLiM: One-shot Quantization and Sparsity with Low-rank Approximation for LLM Weight Compression", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:45", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("shafipour2024seedlm", "2410.10714", "Shafipour, Harrison, Horton, Marker, Bedayat, Mehta, Rastegari, Najibi et al.", 2024, "SeedLM: Compressing LLM Weights into Seeds of Pseudo-Random Generators", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle3/f2_bericht.md:97", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhao2024qspec", "2410.11305", "Zhao, Lu, Wang, Kong, Wu", 2024, "QSpec: Speculative Decoding with Complementary Quantization Schemes", "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP 2025)",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kombinator.md:66", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chiang2024quamba", "2410.13229", "Chiang, Chang, Frumkin, Wu, Marculescu", 2024, "Quamba: A Post-Training Quantization Recipe for Selective State Space Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:299", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("aizpurua2024quantum", "2410.17397", "Aizpurua, Loren, Jahromi, Singh, Orus", 2024, "Quantum Large Language Models via Tensor Network Disentanglers", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:73", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kumar2024scaling", "2411.04330", "Kumar, Ankner, Spector, Bordelon, Muennighoff, Paul, Pehlevan, Ré et al.", 2024, "Scaling Laws for Precision", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:278", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("tang2024bi", "2411.11843", "Tang, Ma, Li, Sun, Shen", 2024, "Bi-Mamba: Towards Accurate 1-Bit State Space Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:239", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("ouyang2024low", "2411.17691", "Ouyang, Ge, Hartvigsen, Zhang, Mi, Yu", 2024, "Low-Bit Quantization Favors Undertrained LLMs: Scaling Laws for Quantized LLMs with 100T Training Tokens", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:12", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("fuengfusin2024harden", "2411.18993", "Fuengfusin, Tamukoh", 2024, "Harden Deep Neural Networks Against Fault Injections Through Weight Scaling", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:9", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("xiang2024dfrot", "2412.00648", "Xiang, Zhang", 2024, "DFRot: Achieving Outlier-Free and Massive Activation-Free for Rotated LLMs with Refined Rotation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:104", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zeng2024gqsa", "2412.17560", "Zeng, Liu, Yang, Chen, Fu, Mei", 2024, "GQSA: Group Quantization and Sparsity for Accelerating Large Language Model Inference", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:237", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("jang2025blockdialect", "2501.01144", "Jang, Tambe", 2025, "BlockDialect: Block-wise Fine-grained Mixed Format Quantization for Energy-Efficient LLM Inference", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:119", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("ashkboos2025halo", "2501.02625", "Ashkboos, Nikdan, Tabesh, Castro, Hoefler, Alistarh", 2025, "HALO: Hadamard-Assisted Lower-Precision Optimization for LLMs", "Advances in Neural Information Processing Systems 38 (NeurIPS 2025), pp. 118871-118896; doi:10.52202/085713-3966",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:29", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2025tensor", "2501.06425", "Zhang, Liu, Yuan, Qin, Yuan, Gu, Yao", 2025, "Tensor Product Attention Is All You Need", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w8_bericht.md:45", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("xu2025mambaquant", "2501.13484", "Xu, Yue, Hu, Yuan, Jiang, Chen, Yu, Xu et al.", 2025, "MambaQuant: Quantizing the Mamba Family with Variance Aligned Rotation Methods", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:298", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("su2025rotatekv", "2501.16383", "Su, Chen, Shen, Wei, Li, Yu, Yuan", 2025, "RotateKV: Accurate and Robust 2-Bit KV Cache Quantization for LLMs via Outlier-Aware Adaptive Rotations", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:79", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kubler2025proximal", "2501.18015", "Kübler, Wang, Sabach, Ansari, Kleindessner, Budhathoki, Cevher, Karypis", 2025, "A Proximal Operator for Inducing 2:4-Sparsity", "Transactions on Machine Learning Research, 2835-8856, 2025 (https://openreview.net/forum?id=AsFbXRIe4q)",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:192", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("shutova2025cache", "2501.19392", "Shutova, Malinovskii, Egiazarian, Kuznedelev, Mazur, Surkov, Ermakov, Alistarh", 2025, "Cache Me If You Must: Adaptive Key-Value Quantization for Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:66", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("albert2025randlora", "2502.00987", "Albert, Zhang, Saratchandran, Rodriguez-Opazo, Hengel, Abbasnejad", 2025, "RandLoRA: Full-rank parameter-efficient fine-tuning of large models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:77", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("han2025polarquant", "2502.02617", "Han, Kacham, Karbasi, Mirrokni, Zandieh", 2025, "PolarQuant: Quantizing KV Caches with Polar Transformation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:35", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2025paretoq", "2502.02631", "Liu, Zhao, Huang, Chen, Zhang, Zhao, Roy, Jin et al.", 2025, "ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:12", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("panferov2025quest", "2502.05003", "Panferov, Chen, Tabesh, Castro, Nikdan, Alistarh", 2025, "QuEST: Stable Training of LLMs with 1-Bit Weights and Activations", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:33", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("choi2025rotate", "2502.15779", "Choi, Song, Lim, Yoo", 2025, "Rotate, Clip, and Partition: Towards W2A4KV4 Quantization by Integrating Rotation and Learnable Non-uniform Quantizer", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:8", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("frantar2025compression", "2502.16440", "Frantar, Evci, Park, Houlsby, Alistarh", 2025, "Compression Scaling Laws:Unifying Sparsity and Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:267", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2025muon", "2502.16982", "Liu, Su, Yao, Jiang, Lai, Du, Qin, Xu et al.", 2025, "Muon is Scalable for LLM Training", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w8_bericht.md:163", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("gottweis2025accelerating", "2502.18864", "Gottweis, Weng, Daryin, Tu, Sirkovic, Myaskovsky, Glowaty, Weissenberger et al.", 2025, "Accelerating scientific discovery with Co-Scientist", "doi:10.1038/s41586-026-10644-y",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kreativforschung.md:188", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("park2025figlut", "2503.06862", "Park, Kwon, Kim, Bae, Park, Lee, Lee", 2025, "FIGLUT: An Energy-Efficient Accelerator Design for FP-INT GEMM Using Look-Up Tables", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:25", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("deng2025vim", "2503.09509", "Deng, Li, Wang, Xu, Gu, Huang", 2025, "ViM-VQ: Efficient Post-Training Vector Quantization for Visual Mamba", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:241", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("georganas2025ml", "2503.13565", "Georganas, Kalamkar, Kozlov, Heinecke", 2025, "ML-SpecQD: Multi-Level Speculative Decoding with Quantized Drafts", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:313", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("peng2025rwkv", "2503.14456", "Peng, Zhang, Goldstein, Alcaide, Du, Hou, Lin, Liu et al.", 2025, "RWKV-7 \"Goose\" with Expressive Dynamic State Evolution", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:21", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("haziza2025accelerating", "2503.16672", "Haziza, Chou, Choudhary, Wehrstedt, Massa, Yu, Jeong, Rao et al.", 2025, "Accelerating Transformer Inference and Training with 2:4 Activation Sparsity", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:36", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chen2025q", "2503.21970", "Chen, Qin, Zhang, Magno, Benini, Li", 2025, "Q-MambaIR: Accurate Quantized Mamba for Efficient Image Restoration", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:242", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chiang2025quamba2", "2503.22879", "Chiang, Chang, Frumkin, Wu, Abdelfattah, Marculescu", 2025, "Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:48", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("ardakani2025llmpi", "2504.02118", "Ardakani, Malekar, Zand", 2025, "LLMPi: Optimizing LLMs for High-Throughput on Raspberry Pi", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:222", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("husom2025sustainable", "2504.03360", "Husom, Goknil, Astekin, Shar, Kåsen, Sen, Mithassel, Soylu", 2025, "Sustainable LLM Inference for Edge AI: Evaluating Quantized LLMs for Energy Efficiency, Output Accuracy, and Inference Latency", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:223", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yamada2025ai", "2504.08066", "Yamada, Lange, Lu, Hu, Lu, Foerster, Clune, Ha", 2025, "The AI Scientist-v2: Workshop-Level Automated Scientific Discovery via Agentic Tree Search", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kreativforschung.md:168", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("xu2025specee", "2504.08850", "Xu, Pan, Zhou, Chen, Li, Lian, Wu, Dai", 2025, "SpecEE: Accelerating Large Language Model Inference with Speculative Early Exiting", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:331", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("ma2025bitnet", "2504.12285", "Ma, Wang, Huang, Zhang, Hu, Song, Xia, Wei", 2025, "BitNet b1.58 2B4T Technical Report", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:15", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wang2025bitnet", "2504.18415", "Wang, Ma, Wei", 2025, "BitNet v2: Native 4-bit Activations with Hadamard Transformation for 1-bit LLMs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w8_bericht.md:107", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("li2025icquant", "2505.00850", "Li, Hanna, Fragouli, Diggavi", 2025, "ICQuant: Index Coding enables Low-bit LLM Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:63", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("ai2025practical", "2505.02222", "AI, :, Shah, Polloreno, Stratos, Monk, Chaluvaraju, Hojel et al.", 2025, "Practical Efficiency of Muon for Pretraining", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w8_bericht.md:169", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chen2025scaling", "2505.14302", "Chen, Zhang, Liu, Zeng, Xue, Liu, Li, Ma et al.", 2025, "Scaling Law for Quantization-Aware Training", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:171", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("castro2025quartet", "2505.14669", "Castro, Panferov, Tabesh, Sieberling, Chen, Nikdan, Ashkboos, Alistarh", 2025, "Quartet: Native FP4 Training Can Be Optimal for Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:79", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("son2025nsnquant", "2505.18231", "Son, Choi, Yoo", 2025, "NSNQuant: A Double Normalization Approach for Calibration-Free Low-Bit Vector Quantization of KV Cache", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:17", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chmiel2025fp4", "2505.19115", "Chmiel, Fishman, Banner, Soudry", 2025, "FP4 All the Way: Fully Quantized Training of LLMs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:301", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2025speculative", "2505.22179", "Zhang, Zhao, Han, Zhao, Xu, Cao, Zhu", 2025, "Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:315", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yue2025pcdvq", "2506.05432", "Yue, Xu, Yuan, Yang, Wu, Nie", 2025, "PCDVQ: Enhancing Vector Quantization for Large Language Models via Polar Coordinate Decoupling", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:17", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("mishra2025recipes", "2506.08027", "Mishra, Stosic, Layton, Micikevicius", 2025, "Recipes for Pre-training LLMs with MXFP8", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:273", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("lopezpiqueres2025metatt", "2506.09105", "Lopez-Piqueres, Deshpande, Ray, Villani, Pistoia, Kumar", 2025, "MetaTT: A Global Tensor-Train Adapter for Parameter-Efficient Fine-Tuning", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w8_bericht.md:127", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("novikov2025alphaevolve", "2506.13131", "Novikov, Vũ, Eisenberger, Dupont, Huang, Wagner, Shirobokov, Kozlovskii et al.", 2025, "AlphaEvolve: A coding agent for scientific and algorithmic discovery", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kreativforschung.md:178", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("lee2025littlebit", "2506.13771", "Lee, Kim, You, Kim", 2025, "LittleBit: Ultra Low-Bit Quantization via Latent Factorization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:140", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2025la", "2507.01299", "Liu, Xu, Wu, Chen, Zhou, Tao, Hu", 2025, "La RoSA: Enhancing LLM Efficiency via Layerwise Rotated Sparse Activation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:300", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("noh2025jack", "2507.04772", "Noh, Kim, Kim, Kim, Kung, Kim", 2025, "Jack Unit: An Area- and Energy-Efficient Multiply-Accumulate (MAC) Unit Supporting Diverse Data Formats", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:176", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("georganas2025pushing", "2508.06753", "Georganas, Kalamkar, Heinecke, Dubey", 2025, "Pushing the Envelope of LLM Inference with Ultra-Low-Bit Quantized Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:26", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("raji2025ecc", "2508.12347", "Raji, Zaree, Soroush", 2025, "An ECC-based Fault Tolerance Approach for DNNs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:9", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("park2025riemannian", "2508.17901", "Park, Kang, Lee, Lee, Kim, Lee", 2025, "Riemannian Optimization for LoRA on the Stiefel Manifold", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:297", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("guo2025optimal", "2509.11177", "Guo, Li, Benini", 2025, "Optimal Brain Restoration for Joint Quantization and Sparsification of LLMs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:46", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("hu2025elucidating", "2509.17791", "Hu, Luschi, Balanca", 2025, "Elucidating the Design Space of FP4 training", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:150", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("lange2025shinkaevolve", "2509.19349", "Lange, Imajuku, Cetin", 2025, "ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kreativforschung.md:183", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("dremov2025compute", "2509.22935", "Dremov, Grangier, Katharopoulos, Hannun", 2025, "Compute-Optimal Quantization-Aware Training", "International Conference on Learning Representations (ICLR), 2026",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:151", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("nvidia2025pretraining", "2509.25149", "NVIDIA, Abecassis, Agrusa, Ahn, Alben, Alborghetti, Andersch, Arayandi et al.", 2025, "Pretraining Large Language Models with NVFP4", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde3/W4_vortest.md:24", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("saxena2025kvlinc", "2510.05373", "Saxena, Roy", 2025, "KVLinC : KV Cache Quantization with Hadamard Rotation and Linear Correction", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:80", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kim2025not", "2510.10964", "Kim, Ewer, Moon, Park, Papailiopoulos", 2025, "Not All Bits Are Equal: Scale-Dependent Memory Optimization Strategies for Reasoning Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:32", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wu2025bitnet", "2510.13998", "Wu, Huang, Wang, Song, Dong, Xia, Wei", 2025, "BitNet Distillation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:49", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2025learning", "2510.20984", "Zhang, Wu, Wang, Lin", 2025, "Learning Grouped Lattice Vector Quantizers for Low-Bit LLM Compression", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:345", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("tang2025convergence", "2510.21314", "Tang, Li, Zou", 2025, "A Convergence Analysis of Adaptive Optimizers under Floating-point Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:328", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("nazri2025karipap", "2510.21844", "Nazri", 2025, "KARIPAP: Quantum-Inspired Tensor Network Compression of Large Language Models Using Infinite Projected Entangled Pair States and Tensor Renormalization Group", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:220", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2025ternaryclip", "2510.21879", "Zhang, Tang, Wu, Hu, Li, Zhang, Zhang, Zhang", 2025, "TernaryCLIP: Efficiently Compressing Vision-Language Models with Ternary Weights and Distilled Knowledge", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:245", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("oh2025t", "2511.13676", "Oh, Nam, Bhattacharjya, Chen, Das, Yun, Jang, Ding et al.", 2025, "T-SAR: A Full-Stack Co-design for CPU-Only Ternary LLM Inference via In-Place SIMD ALU Reorganization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:312", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("xiao2025outlier", "2511.22316", "Xiao, Ji, Li, Liu, Jun, Wang, Li, Zhong et al.", 2025, "Outlier Smoothing with Closed-Form Rotations for W4A4 Large Language Model Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:257", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("huang2025convrot", "2512.03673", "Huang, Han, Zhou, Chen, Zhu, Wang", 2025, "ConvRot: Rotation-Based Plug-and-Play 4-bit Quantization for Diffusion Transformers", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:67", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("szorc2025element", "2512.13480", "Szorc", 2025, "Element-wise Modulation of Random Matrices for Efficient Neural Layers", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:364", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("hoang2025beyond", "2512.21651", "Hoang, Pham, Nguyen, le, Cai, Do", 2025, "Beyond local reconstruction: Geometry-preserving output alignment for binary LLM quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:65", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("gadhikar2025optrot", "2512.24124", "Gadhikar, Grazzi, Hensman", 2025, "OptRot: Mitigating Weight Outliers via Data-Free Rotations for Post-Training Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:190", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("villumsen2026quadratic", "2601.00449", "Villumsen, Sugita", 2026, "Quadratic Unconstrained Binary Optimisation for Training and Regularisation of Binary Neural Networks", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:219", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("krishnan2026stigmergic", "2601.04111", "Krishnan, Mahadevan", 2026, "Stigmergic optimal transport", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle2/k4_ideen.md:13", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("sander2026advancing", "2601.09865", "Sander, Jalaian, Dasari", 2026, "Advancing Model Refinement: Muon-Optimized Distillation and Quantization for LLM Deployment", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:329", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("rezazadeh2026liqss", "2601.12375", "Rezazadeh, Chergui, Gargari, Bennis, Song, Liu, Debbah", 2026, "LiQSS: Post-Transformer Linear Quantum-Inspired State-Space Tensor Networks for Real-Time 6G", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:258", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zeinali2026any", "2601.21069", "Zeinali, Wang, Zhang, Fu", 2026, "Any Orthogonal Transform Will Do: Range Reduction Explains Rotation-Based Quantization for Super-Resolution", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:44", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("nikdan2026eco", "2601.22101", "Nikdan, Zandieh, Alistarh, Mirrokni", 2026, "ECO: Quantized Training without Full-Precision Master Weights", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:163", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("sanjeet2026pushing", "2601.22347", "Sanjeet, Colbert, Monteagudo-Lago, Franco, Umuroglu, Fraser", 2026, "Pushing the Limits of Block Rotations in Post-Training Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:67", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("panferov2026quartet", "2601.22813", "Panferov, Schultheis, Tabesh, Alistarh", 2026, "Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:28", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("lu2026repair", "2602.00076", "Lu, Cho, Jin, Xu", 2026, "Repair Brain Damage: Real-Numbered Error Correction Code for Neural Network", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:32", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("dong2026dissecting", "2602.02047", "Dong, Fan, Tao, Mou, Hu, Tang, Yu, Wang et al.", 2026, "Dissecting Outlier Dynamics in LLM NVFP4 Pretraining", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:149", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chen2026bpdq", "2602.04163", "Chen, Li, Xiong, Wang, Yang, Xiao, Li, Wu et al.", 2026, "BPDQ: Bit-Plane Decomposition Quantization on a Variable Grid for Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:203", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chong2026nanoquant", "2602.06694", "Chong, Kim, Kim, Choi", 2026, "NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_grenzen.md:76", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("nargund2026ternarylm", "2602.07374", "Nargund, Shukla", 2026, "TernaryLM: Memory-Efficient Language Modeling via Native 1.5-Bit Quantization with Adaptive Layer-wise Scaling", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:115", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("xu2026kbvq", "2602.11184", "Xu, Zhao, Hu, Chen, Yang", 2026, "KBVQ-MoE: KLT-guided SVD with Bias-Corrected Vector Quantization for MoE Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:334", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chavan2026s2d", "2602.14432", "Chavan, Lele, Bamba, Dayal, Raghunathan, Gupta", 2026, "S2D: Selective Spectral Decay for Quantization-Friendly Conditioning of Neural Activations", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:103", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("maskey20261", "2602.15563", "Maskey, Eichenberg, Messner, Orr", 2026, "1-Bit Wonder: Improving QAT Performance in the Low-Bit Regime through K-Means Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:9", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("li2026scalebits", "2602.17698", "Li, Chou, Fromm, Liu, Pan, Fragouli", 2026, "ScaleBITS: Scalable Bitwidth Search for Hardware-Aligned Mixed-Precision LLMs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:131", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("guo2026tfl", "2602.17837", "Guo, Chakrabarti, Fan", 2026, "TFL: Targeted Bit-Flip Attack on Large Language Model", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:63", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2026scaling", "2602.19241", "Zhang, Tang, Liang, Zou", 2026, "Scaling Laws for Precision in High-Dimensional Linear Regression", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:11", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2026pquant", "2602.22592", "Zhang, Liu, Hu, Bai, Zhang, Cui", 2026, "pQuant: Towards Effective Low-Bit Language Models via Decoupled Linear Quantization-Aware Training", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:164", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2026attn", "2603.00040", "Zhang, Noto, Tan, Jiang, Lin, Zhou, Zhang", 2026, "Attn-QAT: 4-Bit Attention With Quantization-Aware Training", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:225", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("huang2026quasar", "2603.01399", "Huang, Wen", 2026, "Quasar: Quantized Self-Speculative Acceleration for Rapid Inference via Memory-Efficient Verification", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:314", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("atallah2026layer", "2603.02958", "Atallah, Herrman", 2026, "Layer-wise QUBO-Based Training of CNN Classifiers for Quantum Annealing", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:218", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhu2026new", "2603.03723", "Zhu, Yuan, Roth, Siegel, Jiang", 2026, "A New Class of Geometric Analog Error Correction Codes for Crossbar Based In-Memory Computing", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:32", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("prejzner2026bielik", "2603.04162", "Prejzner", 2026, "Bielik-Q2-Sharp: A Comparative Study of Extreme 2-bit Quantization Methods for a Polish 11B Language Model", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:64", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2026sparse", "2603.05168", "Zhang, Wu, Huang, Wang, Shao, Hao, Chi, Dong et al.", 2026, "Sparse-BitNet: 1.58-bit LLMs are Naturally Friendly to Semi-Structured Sparsity", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:44", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("li2026interleaved", "2603.07975", "Li, Wu, Chen, Yang, Ozcan", 2026, "Interleaved diffractive networks for information transfer through random diffusers", "Laser & Photonics Reviews (2026); doi:10.1002/lpor.71471",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle2/k4_ideen.md:10", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("aggarwal2026rethinking", "2603.08343", "Aggarwal, Kumar", 2026, "Rethinking Attention Output Projection: Structured Hadamard Transforms for Efficient Transformers", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:268", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("lei2026arkv", "2603.08727", "Lei, Ilager", 2026, "ARKV: Adaptive and Resource-Efficient KV Cache Management under Limited Memory Budget for Long-Context Inference in LLMs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:271", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("ouderaa2026leech", "2603.11021", "Ouderaa, Baalen, Whatmough, Nagel", 2026, "Leech Lattice Vector Quantization for Efficient LLM Compression", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:18", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2026rotated", "2603.16382", "Liu, Chen", 2026, "Rotated Robustness: A Training-Free Defense against Bit-Flip Attacks on Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:14", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("topollai2026understanding", "2603.16731", "Topollai, Choromanska", 2026, "Understanding Quantization of Optimizer States in LLM Pre-training: Dynamics of State Staleness and Effectiveness of State Resets", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:135", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2026beyond", "2603.17354", "Zhang, Chen, Su, Liang, Xiong, Xu, Xiao, Tao et al.", 2026, "Beyond Outliers: A Data-Free Layer-wise Mixed-Precision Quantization Approach Driven by Numerical and Structural Dual-Sensitivity", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:134", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wilhelm2026beyond", "2603.20224", "Wilhelm, Wittkopp, Kao", 2026, "Beyond Test-Time Compute Strategies: Advocating Energy-per-Token in LLM Inference", "EuroMLSys2025",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:224", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("bacellar2026from", "2603.22770", "Bacellar, Chemudupati, Nag, Seigler, Lima, França, John", 2026, "From Arithmetic to Logic: The Resilience of Logic and Lookup-Based Neural Networks Under Parameter Bit-Flips", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:9", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("patel2026turboangle", "2603.27467", "Patel", 2026, "TurboAngle: Near-Lossless KV Cache Compression via Uniform Angle Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:35", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("javanmard2026compressing", "2603.28534", "Javanmard, Pandit, Mardani", 2026, "Compressing Transformer Language Models via Matrix Product Operator Decomposition: A Case Study on PicoGPT", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_literatur.md:72", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("bergach2026training", "2604.04440", "Bergach", 2026, "Training Transformers in Cosine Coefficient Space", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:44", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2026stquant", "2604.06836", "Liu, Hu, Xu, Tang, Wang, Yu", 2026, "STQuant: Spatio-Temporal Adaptive Framework for Optimizer Quantization in Large Multimodal Model Training", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:137", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("xu2026bit", "2604.07888", "Xu, Gu, Li, Wang, Liu, Liu, Zhu, Yang et al.", 2026, "Bit-by-Bit: Progressive QAT Strategy with Outlier Channel Splitting for Stable Low-Bit LLMs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:327", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kim2026respinquant", "2604.11080", "Kim, Wee, Kim, Hwang, Lee, Kwak", 2026, "ReSpinQuant: Efficient Layer-Wise LLM Quantization via Subspace Residual Rotation Approximation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:187", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wang2026tron", "2604.16228", "Wang, Xia, Wright, Onodera, Stein, Hu, McMahon, Gigan", 2026, "TRON: Trainable, architecture-reconfigurable random optical neural networks", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-28_welle2/k4_ideen.md:10", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("lin2026duquant", "2604.17789", "Lin, Jia, Xu, Yao, Guo, Wu, Lu, Wei et al.", 2026, "DuQuant++: Fine-grained Rotation Enhances Microscaling FP4 Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:188", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("limisiewicz2026compute", "2605.01188", "Limisiewicz, Pagnoni, Iyer, Lewis, Mehta, Liu, Li, Ghosh et al.", 2026, "Compute Optimal Tokenization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:34", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("benbasat2026quantizing", "2605.06014", "Ben-Basat, Kuszmaul, Mitzenmacher, Portnoy, Vargaftik", 2026, "Quantizing With Randomized Hadamard Transforms: Efficient Heuristic Now Proven", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:65", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("dalberto2026statistical", "2605.08114", "D'Alberto", 2026, "Statistical Inference and Quality Measures of KV Cache Quantisations Inspired by TurboQuant", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:86", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhang2026rdkv", "2605.08317", "Zhang, Guo, Benini, Li", 2026, "RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the KV Cache", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:269", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("islambouli2026aaac", "2605.08692", "IslamBouli, Jin", 2026, "AAAC: Activation-Aware Adaptive Codebooks for 4-bit LLM Weight Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:316", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("an2026rest", "2605.08840", "An, Lu, Zhu, Yu, Zhao, Wu, Tang, Wang", 2026, "ReST-KV: Robust KV Cache Eviction with Layer-wise Output Reconstruction and Spatial-Temporal Smoothing", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:270", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("cim2026pretraining", "2605.09825", "Cim, Arora, Palangappa, Hodak, Dwivedula, Arunachalam, Kandemir", 2026, "Pretraining large language models with MXFP4 on Native FP4 Hardware", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde3/W4_vortest.md:23", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("iyengar2026bcjr", "2605.10655", "Iyengar", 2026, "BCJR-QAT: A Differentiable Relaxation of Trellis-Coded Weight Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:81", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("su2026muonq", "2605.11396", "Su, Zhang, Liu, Zhao, Zhang", 2026, "MuonQ: Enhancing Low-Bit Muon Quantization via Directional Fidelity Optimization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:136", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2026position", "2605.11733", "Liu, Yuan, Tang, Dong, Zhao, Wang, Li, Chu", 2026, "Position: LLM Inference Should Be Evaluated as Energy-to-Token Production", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:224", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("nagar2026beyond", "2605.13383", "Nagar, Lin, Levie", 2026, "Beyond Oversquashing: Understanding Signal Propagation in GNNs Via Observables", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w10_bericht.md:66", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("isogai2026winning", "2605.13979", "Isogai, Yamasaki, Sonoda, Murao", 2026, "Winning Lottery Tickets in Neural Networks via a Quantum-Inspired Classical Algorithm", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:30", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("sharify2026dirotq", "2605.16732", "Sharify, Salmani, Mostafa", 2026, "DiRotQ: Rotation-Aware Quantization for 4-bit Diffusion Transformers", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:191", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yao2026gamma", "2605.18475", "Yao, Zhao, Wang, Han", 2026, "GAMMA: Global Bit Allocation for Mixed-Precision Models under Arbitrary Budgets", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:133", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("duan2026eva", "2605.24144", "Duan, Guo, Wei, Shan, Fu, Chen, Xu, Zhang et al.", 2026, "EVA: Accelerating LLM Decoding via an Efficient Vector Quantization Architecture", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:85", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("pavlov2026influence", "2605.25203", "Pavlov", 2026, "Influence-Inspired Spectral Rotations for Extreme Low-Bit LLM Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:93", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("sharma2026qam", "2605.26339", "Sharma, Dobek", 2026, "QAM-W: Joint 2D Codebook Quantization for LLM Weights via Hadamard Rotation and Activation-Aware Scaling", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:9", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("huang2026not", "2606.02430", "Huang, Di, Li", 2026, "Not All Errors Are Equal: A Systematic Study of Error Propagation in Large Language Model Inference", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W5_ideen.md:23", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("huang2026qift", "2606.02823", "Huang, Tsai", 2026, "Qift: Shift-Friendly No-Zero W2 Post-Training Quantization for Rotated W2A4/KV4 LLM Inference", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/ARCHIV.md:25", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wang2026offq", "2606.07116", "Wang, Mueller, Zhuang, Salzmann, Cavigelli", 2026, "OffQ: Taming Structured Outliers in LLM Quantization by Offsetting", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:189", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("li2026understanding", "2606.09012", "Li, Ma, Cui", 2026, "Understanding Quantization-Aware Training: Gradients at Quantized Weights Bias to the Low-Loss Basin", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:360", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wang2026lc", "2606.10531", "Wang, Yu, Zhao, Wang, Han", 2026, "LC-QAT: Data-Efficient 2-Bit QAT for LLMs via Linear-Constrained Vector Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:83", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhao2026twla", "2606.13054", "Zhao, Xu, Chen, Hu, Jiang, Yang", 2026, "TWLA: Achieving Ternary Weights and Low-Bit Activations for LLMs via Post-Training Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:117", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yoshihara2026different", "2606.13276", "Yoshihara", 2026, "Different Layers, Different Manifolds: Module-Wise Weight-Space Geometry in Transformer Optimization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:295", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("li2026l20", "2606.22189", "Li", 2026, "L20-Edu-135M: An Auditable Single-GPU Study of Data-Efficient Small Language Modeling", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:366", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("domb2026hyperquant", "2606.23406", "Domb, Sackstein, Solberg", 2026, "HyperQuant: A Rate-Distortion-Optimal Quantization Pipeline for Large Language and Diffusion Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:11", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("meng2026sharq", "2606.26587", "Meng, Luo, Zhao, Liu, Zheng, Ma, Zhang", 2026, "SharQ: Bridging Activation Sparsity and FP4 Quantization for LLM Inference", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:128", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("nguyen2026muonssm", "2606.30461", "Nguyen, Vo, Vo, Nguyen, Pham", 2026, "MuonSSM: Orthogonalizing State Space Models for Sequence Modeling", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w11_bericht.md:93", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("dong2026hifa4", "2607.04302", "Dong, Li, Gao, Li, Zhang, Sun, Chen, Zou", 2026, "HiFA4: Training-Free 4-bit FlashAttention on Ascend HIF4 NPUs for LLM Inference", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:228", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yi2026manifoldflow", "2607.04535", "Yi, Song", 2026, "ManifoldFlow: Spectrum-Learnable Stiefel Optimization via SPD Relaxation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:296", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("liu2026prox", "2607.27591", "Liu, Chen, Chen, Yuan, Bai, Wu, Wei", 2026, "Prox: Training-Free FFN Activation Sparsity via Approximate Intermediate-Channel Salience in LLMs", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:130", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kim2026gyrot", "2607.27694", "Kim, Choi, Kim, Oh, Yoo", 2026, "GyRot: Leveraging Hidden Synergy between Rotation and Fine-grained Group Quantization for Low-bit LLM Inference", "Proc. 2026 IEEE Int. Symp. High-Performance Computer Architecture (HPCA), 2026, pp. 1-15; doi:10.1109/HPCA68181.2026.11408453",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:60", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kim2026lightrot", "2607.27704", "Kim, Choi, Oh, Kim, Yoo", 2026, "LightRot: A Light-Weighted Rotation Scheme and Architecture for Accurate Low-Bit Large Language Model Inference", "IEEE Journal on Emerging and Selected Topics in Circuits and Systems, vol. 15, no. 2, pp. 231-243, June 2025; doi:10.1109/JETCAS.2025.3558300",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:24", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yun2026output", "2608.02691", "Yun, Lim, Cheong, Lee, Annavaram, Karimireddy, Yoo", 2026, "Output-Aware Rotation for INT2 KV-Cache Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:78", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("beuria2026lindblad", "2608.04028", "Beuria, Shukla", 2026, "Lindblad-Inspired Multi-Timescale Reservoir Computing with Separable Rotation and Dissipation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w10_bericht.md:117", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("gao2026cubicquant", "2608.06763", "Gao", 2026, "CubicQuant: Parametric Non-Uniform Codebooks for High-Throughput LLM Inference with 1-8-Bit Weights", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:26", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("bingham2026legolm", "2608.08652", "Bingham", 2026, "LegoLM: Structured Weight Sharing for Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:139", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("cheng2026predicting", "2608.12597", "Cheng, Eslamian, Cheng, Zargham, Cheng", 2026, "Predicting When Random Low-Dimensional Reparameterizations Train Neural Networks", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:363", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yang2026fluxbin", "2608.15602", "Yang, Yang, Xiao, Xu, Chen, Liu, Ding, Hu et al.", 2026, "FluxBin: Flexible LUT-based Ultra-low-bit LLM Inference by Algorithm-Kernel Synergy", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:221", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("nahid2026q", "2608.17288", "Nahid, Imu, Gu, Ma, Cai, Xu", 2026, "Q-Interference: Memory-Efficient Phase-Aware Quantum-Inspired Attention", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:285", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("zhan2026continuous", "2608.20738", "Zhan, Gao, Li, Liu, sun", 2026, "Continuous-Time Quantum Walks based Graph Neural Network", "CIKM 2026",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-10-27_welle/w10_bericht.md:66", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kim2026ssdi8", "2608.21952", "Kim, Ko, Kang, Kim, Lee, Lee, Yoon, Jung", 2026, "SSDi8: Accurate and Efficient 8-bit Quantization for State Space Duality", "International Conference on Learning Representations (ICLR), 2026",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:47", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("wang2026beyond", "2608.22322", "Wang", 2026, "Beyond Dense Adam States: Adaptive Log-Space Quantization for Memory-Efficient Optimizers", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:138", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("jokar2026transforms", "2608.25188", "Jokar", 2026, "Transforms for LLM Quantization: The Great Inversion and Format Co-Design", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/phase2/runde1/W6_ideen.md:8", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("malandrino2026unfolding", "2609.02652", "Malandrino", 2026, "Unfolding the Leech Lattice: Fused Multi-Shell Decoding and VRAM Layouts for 2-Bit LLM Weights", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:84", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("kozyrev2026why", "2609.04098", "Kozyrev, Maiboroda", 2026, "Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:154", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("hu2026hardware", "2609.04105", "Hu", 2026, "Hardware-Aware FP4 FlashAttention-4", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:227", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("han2026efq", "2609.09721", "Han, Wan, Wang, Xie, Yan, You, Zhang", 2026, "EFQ-Softmax: Exp-Free Quantization for Softmax", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:226", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("sikdar2026layerroute", "2609.13682", "Sikdar", 2026, "LayerRoute: Adaptive Layer-Skipping with LoRA-Preserved Quality for Efficient LLM Inference", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:333", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("su2026d", "2609.19880", "Su, Liu, Yu, Zhu", 2026, "D-Quant: Driftable Entropy Coding for KV Cache Quantization", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:206", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("cao2026shared", "2610.09342", "Cao, Shao, Qiu, Atarashi, Kashima, Zhao", 2026, "Shared Low-rank Basis Factorization for Data-free Mixture-of-Experts Compression", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/Z1_kombinator.md:98", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("bathula2026embeddings", "2610.22428", "Bathula", 2026, "Embeddings Are Overpriced? A Frozen 16 MB Vocabulary for Small and Ternary Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:356", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("chung2026low", "2610.31646", "Chung, Du", 2026, "Low-Bit N-Gram Embeddings for Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/zyklus/STROM.md:357", "keine eigene Neuheitsbewertung.", "nur Titel", [])

A("hinton2015distilling", "1503.02531", "Hinton, Vinyals, Dean", 2015, "Distilling the Knowledge in a Neural Network", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/bausteine.md:25", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("gao2019compressing", "1904.06194", "Gao, Cheng, He, Xie, Zhao, Ma, Xiang", 2019, "Compressing deep neural networks by matrix product operators", "Phys. Rev. Research 2, 023300 (2020)",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/bausteine.md:7", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("sanh2019distilbert", "1910.01108", "Sanh, Debut, Chaumond, Wolf", 2019, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/bausteine.md:22", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("schoene2021energy", "2108.00808", "Schöne, Ilsche, Bielert et al.", 2021, "Energy Efficiency Aspects of the AMD Zen 2 Architecture", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/bausteine.md:98", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("bouza2023carbon", "2306.08323", "Bouza Heguerte, Bugeau, Lannelongue", 2023, "How to estimate carbon footprint when training deep learning models? A guide and review", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/energiemessung.md:23", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("gu2023minillm", "2306.08543", "Gu, Dong, Wei, Huang", 2023, "MiniLLM: On-Policy Distillation of Large Language Models", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/bausteine.md:23", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("yang2023part", "2312.02741", "Yang, Adamek, Armour", 2023, "Part-time Power Measurements: nvidia-smi's Lack of Attention", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/bausteine.md:104", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("nielsen2024bitnet", "2407.09527", "Nielsen, Schneider-Kamp", 2024, "BitNet b1.58 Reloaded: State-of-the-art Performance Also on Smaller Networks", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/bausteine.md:19", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("muralidharan2024compact", "2407.14679", "Muralidharan, Turuvekere Sreenivas, Joshi et al.", 2024, "Compact Language Models via Pruning and Knowledge Distillation", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/bausteine.md:24", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("thellmann2024multilingual", "2410.08928", "Thellmann, Stadler, Fromm et al.", 2024, "Towards Multilingual LLM Evaluation for European Languages", None,
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/recherche/2026-12_flaggschiff/testsaetze.md:30", "keine eigene Neuheitsbewertung.", "nur Titel", [])
A("pfister2024llammlein", "2411.11171", "Pfister, Wunderle, Hotho", 2024, "LLäMmlein: Transparent, Compact and Competitive German-Only Language Models from Scratch", "ACL 2025",
  "aus Repo-Verweis, nicht gelesen", "Repo-Verweis: INSTITUT/daten/modelle/LLaMmlein_120M/README.md:27", "keine eigene Neuheitsbewertung.", "nur Titel", [])

# ---------------------------------------------------------------- Kernquellen, gegen die Originale geprueft (22.12.2026)
A('frantar2023gptq', '2210.17323', 'Frantar, Ashkboos, Hoefler, Alistarh', 2023, 'GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers', 'ICLR 2023', 'Gewichtsquantisierung nach dem Training mit Fehlerrueckgabe ueber eine naeherungsweise Hesse-Matrix.', 'Vergleichsmethode Quantisierung', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('xiao2023smoothquant', '2211.10438', 'Xiao, Lin, Seznec, Wu, Demouth, Han', 2023, 'SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models', 'ICML 2023', 'Verschiebt die Quantisierungsschwierigkeit von Aktivierungen auf Gewichte; fuer W8A8 entworfen.', 'Kontrolle L01', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('dettmers2022llmint8', '2208.07339', 'Dettmers, Lewis, Belkada, Zettlemoyer', 2022, 'LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale', 'NeurIPS 2022', 'Systematische Ausreissermerkmale ab etwa 6,7 Mrd. Parametern (OPT); Autoren: eher Perplexitaet als reine Groesse entscheidend.', 'Skalenregime Rotation/Quantisierung', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('zhang2023h2o', '2306.14048', 'Zhang, Sheng, Zhou, Chen, Zheng, Cai, Song, Tian, Ré, Barrett, Wang, Chen', 2023, 'H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models', 'NeurIPS 2023', 'KV-Cache-Verdraengung nach aufsummierten Aufmerksamkeitswerten (Potenzgesetz).', 'Kontrolle L15', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('drineas2006matrixmult', None, 'Drineas, Kannan, Mahoney', 2006, 'Fast Monte Carlo Algorithms for Matrices I: Approximating Matrix Multiplication', 'SIAM J. Comput. 36(1)', 'Randomisierte Matrixmultiplikation: Spalten mit p proportional zu ||A_j||*||B_j|| sind optimal (erwarteter Frobeniusfehler).', 'Born-Sampling; Pruning-Wichtigkeit', 'keine eigene Neuheitsbewertung.', 'nur Titel', [])
A('needell2016sgd', '1310.5715', 'Needell, Srebro, Ward', 2016, 'Stochastic Gradient Descent, Weighted Sampling, and the Randomized Kaczmarz algorithm', 'Mathematical Programming 155 (2016); Kurzfassung NeurIPS 2014', 'Gewichtetes SGD: Ziehen nach Lipschitz-Konstanten (nicht nach momentaner Gradientennorm), teilweise verzerrte Mischung mit der Gleichverteilung.', 'Born-Sampling TR02', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('zhao2015importance', '1401.2753', 'Zhao, Zhang', 2015, 'Stochastic Optimization with Importance Sampling for Regularized Loss Minimization', 'ICML 2015', 'Varianzminimales Ziehen proportional zur Gradientennorm; praktisch ueber Schranken.', 'Born-Sampling TR02', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('leviathan2023speculative', '2211.17192', 'Leviathan, Kalman, Matias', 2023, 'Fast Inference from Transformers via Speculative Decoding', 'ICML 2023', 'Spekulatives Dekodieren, ausgabeverteilung-erhaltend; 2x-3x auf T5-XXL.', 'Spekulatives Dekodieren', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('chen2023speculativesampling', '2302.01318', 'Chen, Borgeaud, Irving, Lespiau, Sifre, Jumper', 2023, 'Accelerating Large Language Model Decoding with Speculative Sampling', 'arXiv', 'Spekulatives Sampling, unabhaengig von Leviathan et al.', 'Spekulatives Dekodieren', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('molchanov2017pruning', '1611.06440', 'Molchanov, Tyree, Karras, Aila, Kautz', 2017, 'Pruning Convolutional Neural Networks for Resource Efficient Inference', 'ICLR 2017', 'Taylor-Kriterium aus Aktivierung mal Gradient fuer Merkmalskarten.', 'Kontrolle Pruning W14', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('molchanov2019importance', '1906.10771', 'Molchanov, Mallya, Tyree, Frosio, Kautz', 2019, 'Importance Estimation for Neural Network Pruning', 'CVPR 2019', 'Wichtigkeit als quadrierte Verlustaenderung, Taylor-Naeherung aus Gradient mal Gewicht.', 'Kontrolle Pruning W14', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('sun2024wanda', '2306.11695', 'Sun, Liu, Bair, Kolter', 2024, 'A Simple and Effective Pruning Approach for Large Language Models', 'ICLR 2024', 'Gewichtswichtigkeit |W_ij| mal Norm des Eingangsmerkmals, ohne Nachtraining.', 'Kontrolle Pruning', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('teerapittayanon2016branchynet', '1709.01686', 'Teerapittayanon, McDanel, Kung', 2016, 'BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks', 'ICPR 2016', 'Fruehe Ausgaenge nach Entropie der Vorhersage.', 'Kaskade/Fruehausstieg', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('panahi2020word2ket', '1911.04975', 'Panahi, Saeedi, Arodz', 2020, 'word2ket: Space-efficient Word Embeddings inspired by Quantum Entanglement', 'ICLR 2020', 'Speichersparende Einbettungen als Summen von Tensorprodukten.', 'W13', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('blalock2020pruning', '2003.03033', 'Blalock, Gonzalez Ortiz, Frankle, Guttag', 2020, 'What is the State of Neural Network Pruning?', 'MLSys 2020', 'Meta-Analyse von 81 Pruning-Arbeiten; fordert mehrere Betriebspunkte und Paare.', 'Bewertungsprotokoll', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('dehghani2022misnomer', '2110.12894', 'Dehghani, Arnab, Beyer, Vaswani, Tay', 2022, 'The Efficiency Misnomer', 'ICLR 2022', 'Parameterzahl, FLOPs und Laufzeit koennen sich widersprechen.', 'Bewertungsprotokoll', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('melis2018evaluation', '1707.05589', 'Melis, Dyer, Blunsom', 2018, 'On the State of the Art of Evaluation in Neural Language Models', 'ICLR 2018', 'Gut getunte LSTMs schlagen neuere Architekturen.', 'Bewertungsprotokoll', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('lucic2018gans', '1711.10337', 'Lucic, Kurach, Michalski, Gelly, Bousquet', 2018, 'Are GANs Created Equal? A Large-Scale Study', 'NeurIPS 2018', 'Bei gleichem Suchbudget keine GAN-Variante durchgehend besser.', 'Bewertungsprotokoll', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('dacrema2019progress', '1907.06902', 'Ferrari Dacrema, Cremonesi, Jannach', 2019, 'Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches', 'RecSys 2019', 'Einfache getunte Baselines schlagen die meisten neuen Empfehlungsverfahren.', 'Bewertungsprotokoll', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('bouthillier2021variance', '2103.03098', 'Bouthillier, Delaunay, Bronzi, Trofimov, Nichyporuk, Szeto, Sepah, Raff, Madan, Voleti, Ebrahimi Kahou, Michalski, Serdyuk, Arbel, Pal, Varoquaux, Vincent', 2021, 'Accounting for Variance in Machine Learning Benchmarks', 'MLSys 2021', 'Mehrere Varianzquellen variieren; Entscheidungsregel ueber P(A>B).', 'Bewertungsprotokoll', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('agarwal2021precipice', '2108.13264', 'Agarwal, Schwarzer, Castro, Courville, Bellemare', 2021, 'Deep Reinforcement Learning at the Edge of the Statistical Precipice', 'NeurIPS 2021', 'Bootstrap-Intervalle und Interquartilsmittel bei wenigen Laeufen.', 'Bewertungsprotokoll', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('jaiswal2024truth', '2310.01382', 'Jaiswal, Gan, Du, Zhang, Wang, Yang', 2024, 'Compressing LLMs: The Truth is Rarely Pure and Never Simple', 'ICLR 2024', 'Perplexitaet uebersieht Faehigkeitsverluste komprimierter Modelle.', 'Bewertungsprotokoll', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('huang2021powerofdata', '2011.01938', 'Huang, Broughton, Mohseni, Babbush, Boixo, Neven, McClean', 2021, 'Power of data in quantum machine learning', 'Nature Communications 12, 2631', 'Mit Daten koennen klassische Verfahren mit Quantenmodellen mithalten.', 'Kap. 3.4', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('rahimi2007randomfeatures', None, 'Rahimi, Recht', 2007, 'Random Features for Large-Scale Kernel Machines', 'NIPS 2007', 'Zufaellige Fourier-Merkmale fuer Kernelverfahren.', 'Kap. 3.1', 'keine eigene Neuheitsbewertung.', 'nur Titel', [])
A('liu2019rethinking', '1810.05270', 'Liu, Sun, Zhou, Huang, Darrell', 2019, 'Rethinking the Value of Network Pruning', 'ICLR 2019', 'Kleines Netz von Null oft so gut wie geprunt.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('gale2019sparsity', '1902.09574', 'Gale, Elsen, Hooker', 2019, 'The State of Sparsity in Deep Neural Networks', 'arXiv', 'Magnitude-Pruning ist eine starke Baseline.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('lipton2018troubling', '1807.03341', 'Lipton, Steinhardt', 2018, 'Troubling Trends in Machine Learning Scholarship', 'ICML 2018 Debates', 'Kritik an ungeklaerten Gewinnquellen in ML-Arbeiten.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('dodge2019showyourwork', '1909.03004', 'Dodge, Gururangan, Card, Schwartz, Smith', 2019, 'Show Your Work: Improved Reporting of Experimental Results', 'EMNLP-IJCNLP 2019', 'Erwartete Bestleistung als Funktion des Tuningbudgets.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('kaplan2020scaling', '2001.08361', 'Kaplan, McCandlish, Henighan, Brown, Chess, Child, Gray, Radford, Wu, Amodei', 2020, 'Scaling Laws for Neural Language Models', 'arXiv', 'Skalierungsgesetze fuer Sprachmodelle.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('ethayarajh2020utility', '2009.13888', 'Ethayarajh, Jurafsky', 2020, 'Utility is in the Eye of the User: A Critique of NLP Leaderboards', 'EMNLP 2020', 'Kritik an Bestenlisten ohne Kostenmasse.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('nie2020opinions', '2010.03532', 'Nie, Zhou, Bansal', 2020, 'What Can We Learn from Collective Human Opinions on Natural Language Inference Data?', 'EMNLP 2020', 'Menschliche Uneinigkeit bei NLI-Daten.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('dettmers2023fourbit', '2212.09720', 'Dettmers, Zettlemoyer', 2022, 'The case for 4-bit precision: k-bit Inference Scaling Laws', 'arXiv', '4 Bit meist optimal je Gesamtbit.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('lin2024awq', '2306.00978', 'Lin, Tang, Tang, Yang, Chen, Wang, Xiao, Dang, Gan, Han', 2024, 'AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration', 'MLSys 2024', 'Aktivierungsgewichtete Skalierung vor dem Runden.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('pearce2024reconciling', '2406.12907', 'Pearce, Song', 2024, 'Reconciling Kaplan and Chinchilla Scaling Laws', 'TMLR 2024', 'Erklaert Unterschiede Kaplan gegen Chinchilla.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('porian2024discrepancies', '2406.19146', 'Porian, Wortsman, Jitsev, Schmidt, Carmon', 2024, 'Resolving Discrepancies in Compute-Optimal Scaling of Language Models', 'NeurIPS 2024', 'Klaert Abweichungen compute-optimaler Skalierung.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('liu2025teal', '2408.14690', 'Liu, Ponnusamy, Cai, Guo, Kim, Athiwaratkun', 2025, 'Training-Free Activation Sparsity in Large Language Models', 'ICLR 2025', 'Trainingsfreie Aktivierungssparsity.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('singh2026certifying', '2608.15046', 'Singh', 2026, 'Certifying Compressed Language Models: An Audit and a Statistical Toolkit', 'arXiv', 'Pruefung von Behauptungen verlustfreier Kompression.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])
A('knopov2026equivalence', '2610.23700', 'Knopov, Shvai', 2026, 'Equivalence testing and run-count design for stochastic machine-learning experiments', 'arXiv', 'Aequivalenztests und Laufzahlplanung.', 'Methodik Vergleiche', 'keine eigene Neuheitsbewertung.', 'Auszug', [])

ALLE = _E


# ---------------------------------------------------------------------------------------------
# Neuheitspruefungen des Instituts (nicht wiederholen!). urteil: bekannt | teilweise_bekannt |
# nicht_gefunden (= Neuheit plausibel) | neue_verbindung | gegenbefund | offen
# ---------------------------------------------------------------------------------------------
PRUEFUNGEN = [
    dict(id="N-A", datum="2026-10-07", datei="INSTITUT/NEUHEIT_BORN_MAGIE.md", aussage="Born-Auslese (|psi|^2) vs. lineare Auslese, gleiche Schaltung, gleiche Parameterzahl",
         urteil="teilweise_bekannt", begriffe=["born-auslese", "klassifikationskopf"],
         arbeiten=["cvnn_kopf2026", "wellenfunktion_sprache2026", "quantum_shortcut2026", "qnbm", "unitary_rnn2015"],
         hinweis="Prinzip als Ablation in Klassifikationskoepfen/Sequenzmodellen vorhanden, gemischte Evidenz (Kalibrierung: linear besser). Neu nur die kontrollierte Ablation an Butterfly-Schicht (Ry/Rz + CNOT-Ring) bei gleicher Parameterzahl. Keine Prioritaet fuer das Born-Prinzip beanspruchen.",
         grenzen="Nur Suchtreffer-Zusammenfassungen; Vorwaertszitate (Semantic Scholar) nicht geprueft."),
    dict(id="N-B", datum="2026-10-07", datei="INSTITUT/NEUHEIT_BORN_MAGIE.md", aussage="Magie als Kompressionsmass: wenige Nicht-Clifford-Winkel tragen den Nutzen, Rest auf k*pi/2 runden (nach dem Training)",
         urteil="teilweise_bekannt", begriffe=["magie-kompression", "clifford-initialisierung", "t-zaehlung", "pruning-pqc"],
         arbeiten=["ravi2022cafqa", "cheng2022clifford_init", "stabilizer_bootstrap2024", "kulshrestha2024qadaprune", "kissinger2020t_reduktion", "t_count_numerisch2026", "nqs_nonstab_regime2026", "maronese2026expressibility", "kyriienko2025diskret", "xu2025butterflyquant"],
         hinweis="Einzelbausteine bekannt (Clifford als Initialisierung, T-Zahl als Compilerkosten, Pruning auf 0). Post-hoc-Clifford-Rundung einer trainierten, klassisch gerechneten Schicht als Kompressionsmass: nicht gefunden. Opus-Anmerkung: Magie ist fuer die Quantenausfuehrung reale Kostengroesse (Q2, T ~ 31 k), fuer die klassische Butterfly-Ausfuehrung nur 'multiplikationsfrei' - beide Lesarten trennen.",
         grenzen="Negativbefund unter eingeschraenkter Suche; Zitierungen der Nachbarn nicht geprueft."),
    dict(id="N-M7", datum="2026-09-28", datei="INSTITUT/recherche/2026-09-28_neuheit_magie.md", aussage="Magie-Budget-Linie (Vorgabe 7): Magie-Konzentration, Hybrid-Kaskade, Magie vs. Datenmenge, Magiebedarf-Praediktor",
         urteil="nicht_gefunden", begriffe=["magie-konzentration", "hybrid-kaskade", "magiebedarf-praediktor", "magie-dosis", "sre"],
         arbeiten=["quantum_resources2024", "nqs_nonstab2025", "stabilizer_klassifikator2025", "zx_parametrisiert2024", "clifford_perturbation_em2024", "rotations_hadamard2024", "ncc_ws2023", "vqa_eft2024", "adaptive_pruning_qfim2024", "sre_ml2025", "sre_gnn2025", "no_reference_free2026", "anticoncentration2025", "mnisq2026"],
         hinweis="Magie-Konzentration, Magie vs. Datenmenge, Magiebedarf-Praediktor: nichts Vergleichbares gefunden (Einzelaussage). Hybrid-Kaskade: teilweise publiziert als Mechanismus-Genre (BranchyNet 2016, partial QEC), Kombination 'Stufe nach T-Zahl' nicht gefunden - als Kombination bekannter Bausteine kennzeichnen. Abgrenzung zu CAFQA/NCC-WS in der Arbeit explizit.",
         grenzen="Nur Abstracts/Snippets; NeurIPS/ICML-QML-Workshops schlecht indexiert; zweite Runde dblp/Google Scholar mit 'magic concentration' und 'loss-ranked Clifford rounding' offen."),
    dict(id="N-C", datum="2026-09-29", datei="INSTITUT/recherche/2026-09-29_clifford_klassifikatoren.md", aussage="Reine Clifford-Schaltung per diskreter Suche als fertiger Bildklassifikator (Endmodell), gleichwertig zum voll trainierten VQC",
         urteil="nicht_gefunden", begriffe=["clifford-endmodell", "clifford-suche-diskret", "gottesman-knill", "klassische-simulierbarkeit"],
         arbeiten=["ravi2022cafqa", "cheng2022clifford_init", "meyer2025lce", "bravyi2019lowrank", "lipardi2026magic_qas", "delorenzis2025qelm", "bowles2024better", "bermejo2024qcnn", "cerezo2025bp_sim", "landman2023rff", "schuld2021encoding", "gottesman1998", "aaronson2004chp", "leone2022sre", "ivaki2025reservoir", "maronese2026expressibility", "hadamard_muster_mnist2024", "lu2023qasbench"],
         hinweis="Keine Arbeit gefunden, die (a) reine Clifford-Schaltung (b) per diskreter Suche (c) als Endmodell (d) fuer Bildklassifikation (e) mit Vergleich zum voll trainierten VQC zeigt. Ehrliche Formulierung: klassisch simulierbar (Gottesman-Knill), KEIN Quantenvorteil; Amplitudenkodierung ist der teure Nicht-Clifford-Teil. Vorsicht: 'Clifford' auch als Clifford-ALGEBREN.",
         grenzen="Wenige Suchanfragen, nur Abstracts."),
    dict(id="N-I036v2", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_neuheit_I-036-v2.md", aussage="Clifford-Klassifikator = quadrierter lokaler Block-Walsh ueber vorzeichenmaskierten Pixeln (Maske vs. Blockwahl)",
         urteil="nicht_gefunden", begriffe=["clifford-endmodell", "hadamard-walsh", "clifford-initialisierung"],
         arbeiten=["pan2021wht", "wht_cnn2025", "cmps2024", "i036_v2_html", "i036_v2_pdf", "i036_v2_2605", "i036_v2_2608"],
         hinweis="Neuheit plausibel (neue Zusammenhaenge: Clifford-QML <-> maskierter Block-Walsh). Bekannt: WHT als NN-Schicht, Clifford-Simulierbarkeit, Clifford-Start fuer VQAs.",
         grenzen="Drei Suchanfragen, nur Snippets."),
    dict(id="N-I036v3", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_neuheit_I-036-v3.md", aussage="Rolle der quadratischen Vorzeichenmaske (Rang, Seed-Transfer) in Clifford-Klassifikatoren",
         urteil="nicht_gefunden", begriffe=["clifford-quadratform", "phasenmaske", "gf2"],
         arbeiten=["dehaene2003clifford", "ncc_phase_2022", "stab_lernen_2609_10974", "stab_lernen_2607_02444", "materialisierung2026", "single_photon_cs2026"],
         hinweis="Keine Arbeit zur Rolle der quadratischen Phase in Clifford-Klassifikatoren gefunden. Zu zitieren: Dehaene & De Moor 2003; gelernte Phasenmasken in optischer Klassifikation (2604.25480, vor der Arbeit lesen).",
         grenzen="Zwei Suchanfragen, nur Snippets."),
    dict(id="N-STRUKTUR", datum="2026-10-06", datei="INSTITUT/recherche/2026-10-06_literatur_struktur.md", aussage="Strukturierte (Hadamard*Diagonal) Mischung + Quadrat als Born-artige Auslese",
         urteil="bekannt", begriffe=["strukturierte-schichten", "quadrat-aktivierung", "zufallsmerkmale-opu", "hadamard-walsh", "polynomkern"],
         arbeiten=["le2013fastfood", "yu2016sorf", "yang2015deepfried", "moczulski2016acdc", "sindhwani2015structured", "dao2019butterfly", "kaleidoscope2020", "dao2022monarch", "chen2022pixelfly", "qiu2024compute", "gonon2025kronecker_sparse", "saade2016opu", "ohana2020opu_kerne", "karnick", "livni2014", "so2021primer", "born_text_2022", "stoudenmire2016", "landman2023rff", "qelm_bilder2024", "delorenzis2025qelm", "shofar2022", "fewshots2024", "samplingnoise2024"],
         hinweis="Bekannt: Struktur-Mischung, Zufallsprojektion + |.|^2, Quadrat als Aktivierung, Polynomkern-Naeherung, Surrogate. Moeglicherweise neu (nur 'nicht gefunden'): kontrollierter gepaarter Vergleich Quadrat vs |z| vs ReLU nach DERSELBEN festen Mischung (I-038 H-G, I-039-v2); Befund, dass der Vorsprung aus Mischung + Gruppierung kommt; Skalierung 16->32 (I-041); I-040-v2 H4. Vertretbar: 'bekannte Bausteine, neu kombiniert und ehrlich vermessen'. Nicht vertretbar: 'erstmals', 'neue Architektur'.",
         grenzen="Volltext erst in 2026-10-07_volltext_arxiv.md nachgeholt."),
    dict(id="N-VOLLTEXT1", datum="2026-10-07", datei="INSTITUT/recherche/2026-10-07_volltext_arxiv.md", aussage="Volltextpruefung: Deep Fried Convnets, Fastfood, OPU, Primer, Monarch, Pixelated Butterfly; I-040-v2 H4",
         urteil="neue_verbindung", begriffe=["strukturierte-schichten", "quadrat-aktivierung", "information-pro-schuss", "schusszahl"],
         arbeiten=["yang2015deepfried", "le2013fastfood", "saade2016opu", "ohana2020opu_kerne", "so2021primer", "dao2022monarch", "chen2022pixelfly", "sbaiz2021singlephoton", "hu2023eigentasks", "recio2024singleshot", "yomo2025", "shofar2022", "firstphoton2024"],
         hinweis="I-044-v2 berechtigt (Deep Fried: weder linearer noch budgetgleicher Gegner). Quadrat gegen |z| in Saade/Ohana/Fastfood/Primer NICHT gemacht -> eigene Ablation eigenstaendig. Fastfood-Zeitgewinn ab n~1.024 extern gestuetzt (Pixelfly Fussn. 4). I-040-v2 H4: neue Verbindung, nicht neu; Sbaiz 2021 und Hu 2023 zwingend zitieren; H2 (schussbewusster Kopf) hat Vorlaeufer (Yomo, ShofaR).",
         grenzen="Volltexte aus arXiv-PDFs gelesen."),
    dict(id="N-VOLLTEXT2", datum="2026-10-07", datei="INSTITUT/recherche/2026-10-07_volltext_2.md", aussage="A Struktur bei wenigen Epochen; B Pareto exakte Genauigkeit x Bit/Schuss; C Clifford-Zelle vs BitNet-ternaer; D sqrt(L)-Gesetz fuer Adapterlagen",
         urteil="neue_verbindung", begriffe=["strukturierte-schichten", "information-pro-schuss", "quantisierung-ternaer", "adapter-peft", "skalierungsgesetze", "lie-algebra"],
         arbeiten=["qiu2024compute", "qiu2025linear", "sbaiz2021singlephoton", "hu2023eigentasks", "banchi2021qib", "ma2023photonen", "ilias2026einzelschuss", "bitnet158", "xu2025butterflyquant", "pan2021wht", "clifford_equivariant2023", "hadamard_klassisch_hadanet2019", "hadamard_nn_2018", "larocca2021lie", "oft2023", "zhang2024scaling_peft", "rslora2023", "lora_miub2025", "zhang2022gradient_skalierung", "ghorbani2021kernel", "ba2022onestep", "dao2022monarch", "chen2022pixelfly"],
         hinweis="Alle vier Teile 'neue Verbindung' (Bausteine einzeln bekannt, direkter Vergleich/Gesetz nicht gefunden). D: bekannt sind fruehe Saettigung (Quantum-PEFT ab L=3, BOFT) und PEFT-Exponenten ~0 (Zhang 2024).",
         grenzen="Volltext-Zeilen mit [P] (Paper) / [S] (Schluss) gekennzeichnet."),
    dict(id="N-QUADRAT-ADAPTER", datum="2026-10-07", datei="INSTITUT/recherche/2026-10-07_literatur_struktur_quadrat.md", aussage="Strukturierte Mischung + Quadrat als Adapter-Zweig (I-045-v2)",
         urteil="teilweise_bekannt", begriffe=["quadrat-aktivierung", "adapter-peft", "strukturierte-schichten", "hadamard-walsh"],
         arbeiten=["needle2", "le2013fastfood", "yang2015deepfried", "sindhwani2015structured", "dao2022monarch", "so2021primer", "relu2_sparsitaet2024", "hadamard_adapter2024"],
         hinweis="Naechster Nachbar Needle 2 'Hadamard MLP' (Projektseite, SiLU statt Quadrat): Idee Hadamard-Mischung/Nichtlinearitaet/Rueckmischung/3 Diagonalen nicht neu. Quadratischer Adapterzweig nicht gefunden; Neuheit des Bausteins nicht behaupten, Needle-2-Naehe nennen.",
         grenzen="6 Suchanfragen, nur Titel/Zusammenfassungen; Needle ist keine Peer-Review-Quelle."),
    dict(id="N-BREIT01", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/01_holevo.md", aussage="Informationsausbeute je Schuss relativ zu log2 K als Guetemass fuer Born-Klassifikatoren; Clifford-Maske auf I(C;X) optimieren",
         urteil="nicht_gefunden", begriffe=["information-pro-schuss", "holevo", "schusszahl"],
         arbeiten=["qdt_info_schuss2025", "yomo2025", "shofar2022", "recio2024singleshot", "amplitude_limits2025", "audenaert2007chernoff", "huang2020shadows", "aaronson2017shadow", "brassard2000amplitude", "buhrman2001fingerprint", "chen2022speicher", "measure_first2023", "fano_2019", "bennett_wiesner_superdense"],
         hinweis="Information pro Schuss bei Quantum Decision Trees und Margen-Schuss-Schranken gefunden; Fano/Holevo einzeln Standard. Als Kennzahl fuer Born-Klassifikatoren: nicht gefunden.",
         grenzen="Nur Auszuege."),
    dict(id="N-BREIT02", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/02_trainierbar_simulierbar.md", aussage="Magie-Budget k als Regler fuer Surrogat-Genauigkeit; Clifford/Magie-Strukturen und Parametereffizienz; Var(dL) vs (n,k); Rang <-> Verschraenkung <-> Trainingsgewinn",
         urteil="nicht_gefunden", begriffe=["klassische-simulierbarkeit", "dequantisierung", "trainierbarkeit", "magie-dosis", "lie-algebra"],
         arbeiten=["cerezo2025bp_sim", "mcclean2018bp", "schreiber2023surrogat", "shin2024tn_dequant", "gilfuster2025", "bowles2024better", "goh2025gsim", "rudolph2023lowesa", "angrisani2025pauli", "heyraud2023", "zhang2024lernbarkeit_clifford", "wang2026lernbar_nicht_simulierbar", "mbl_hea2024", "mbl_variational2024", "larocca2025uebersicht", "schuld_killoran2022", "tang2019", "chia2022sampling", "cotler2021revisiting", "entanglement_geometry_2607_17872", "bravyi2016gosset"],
         hinweis="Kein anerkanntes Beispiel 'trainierbar + beweisbar nicht simulierbar + nuetzlich auf klassischen Daten' bekannt. Fourier-Surrogate und Pauli-Propagation bekannt; Magie-Budget als Regler, Var(dL) vs (n,k), Rang<->Verschraenkung<->Trainingsgewinn: nicht gefunden.",
         grenzen="Websuche-Budget erschoepft; fast alles nur Auszuege."),
    dict(id="N-BREIT03", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/03_datenladen.md", aussage="Datensatz-optimierter Clifford am Lader (T-Zahl des Ladens), T-Budget als Trainingsgrenze am Lader, Walsh-Raum-Laden",
         urteil="teilweise_bekannt", begriffe=["zustandspraeparation", "approximatives-laden", "hadamard-walsh", "t-zaehlung", "clifford-orakel"],
         arbeiten=["boosari_walsh2026", "walsh_2307_08384", "stab_qram2025", "cmps2024", "west2023approx", "gosset_kothari", "optimal_t_sparsity2026", "luo_li_sparse", "shende2006", "zustandspraep_cnot_unter2021", "dilip2022mps", "holmes_matsuura", "fourier_mps2024", "jaques_rattew_qram", "perezsalinas2020reupload"],
         hinweis="Walsh-Raum als Laderaum NICHT neu (Boosari 2609.28760, Zylberman-Debbasch). Neu hoechstens: Kopplung mit Winkelrundung aufs Clifford-Gitter / T-Budget-Rechnung eines Klassifikators. West 2023 optimiert Tiefe, nicht T.",
         grenzen="Snippet-basiert; Gosset-Kothari/Luo-Li-Volltext offen."),
    dict(id="N-BREIT04", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/04_magie.md", aussage="Magie-Konzentration (M50/M90), Magiebedarf vs Anzahl Klassen, Accuracy vs T-Count Pareto, Clifford-Rang vs Nicht-Clifford-Zahl",
         urteil="nicht_gefunden", begriffe=["magie-konzentration", "magie-dosis", "sre", "t-zaehlung", "magiebedarf-praediktor"],
         arbeiten=["leone2022sre", "magic_robustness_1807_10296", "sre_nullitaet2026", "sre_xor_fwht2025", "sre_saettigung2025", "bravyi2016gosset", "shallow_magic_depth2025", "begusic2023clifford_perturbation", "ross_selinger2014", "kliuchnikov2023synthese", "nn_synthese2025", "gidney2024cultivation", "gidney2025cultivation_surface", "gidney2025rsa", "almost_ft_qml2025", "grewal2025t_dotiert", "wang2026lernbar_nicht_simulierbar", "ivaki2025reservoir", "qrc_magie2026", "nonstab_optimierung2025", "lipardi2026magic_qas", "magie_vorteil2024", "magie_vorteil_zurueck2025", "gu2024pseudomagie", "meyer2025lce", "sim_verrauschte_magie2026"],
         hinweis="Begriff 'Magie-Konzentration einer Aufgabe (M50/M90)' nicht gefunden. QRC-Arbeit 2607.12035 ('Magie unverzichtbar') steht QIRE-Befund MNIST gegenueber; Ivaki: Optimum nahe Universalitaet, keine Konzentration. 'T-Gatter ~ CNOT-Kosten' gilt nur fuer fehlerkorrigierte Rechner mit Cultivation.",
         grenzen="Nur Auszuege."),
    dict(id="N-BREIT05", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/05_parametereffizienz.md", aussage="Bit-Budget-Pareto statt Parameterzahl; geteilte Maske / niedriger Rang; gelernte Zuordnung gruppierter Basiszustaende",
         urteil="nicht_gefunden", begriffe=["parametereffizienz", "mdl", "quantisierung-ternaer", "tsetlin"],
         arbeiten=["chen2015hashednets", "courbariaux2016", "twn2016", "blier2018", "frankle2019lottery", "li2018intrinsic", "aghajanyan2021", "tsetlin_fuzzy2023", "tsetlin_2025", "stoudenmire2016"],
         hinweis="Gesamt-Bit-Vergleich QML vs. klassisch (Softmax/MLP/TM): nur Blier&Ollivier fuer Codelaenge und Binaer/Ternaer-Arbeiten fuer Bit pro Gewicht; kein QML-Vergleich auf Gesamtbitbasis gefunden.",
         grenzen="Suchbudget erschoepft, ca. 15 Suchen; vor Veroeffentlichung nachsuchen."),
    dict(id="N-BREIT06", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/06_skalierung.md", aussage="Skalierungsgesetz 'Verlustgewinn gegen Breite' mit Exponent bei log-d-Parametern (QIRE-Adapter)",
         urteil="nicht_gefunden", begriffe=["skalierungsgesetze", "adapter-peft", "quanten-peft", "lie-algebra"],
         arbeiten=["quantum_peft2025", "quanta2024", "quic2025", "boft2023", "krona2022", "kronlora2025", "hoffmann2022chinchilla", "besiroglu2024chinchilla_repl", "caballero2022bnsl", "caro2022generalisierung", "scaling_hybrid_qnn2026", "ohno2026lie_scaling", "rydberggpt2026", "rydberggpt_methode2024", "dao_monarch_mixer2023", "finetuning_gesetze2025"],
         hinweis="Quantum-PEFT: log-Parameterzahl; QuanTA: Qualitaetsskalierung; BOFT: d log d. Gesetz mit explizitem Exponenten bei log-d-Parametern: nicht gefunden (Snippet-Ebene).",
         grenzen="Nur Auszuege."),
    dict(id="N-BREIT07", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/07_quanten_sprachmodelle.md", aussage="Adapter mit log-Breite-Parametern; diskret/Clifford im LLM-Adapter; Born-Regel als Attention; Adapter-Skalierung",
         urteil="nicht_gefunden", begriffe=["adapter-peft", "quanten-peft", "quanten-nlp", "born-auslese", "tensornetz-kompression"],
         arbeiten=["qpa2025", "qtha2025", "quanta2024", "hyperq2026", "quixer2024", "duneau2024", "quantum_llm_ft2025", "hyquT2025", "lambeq2021", "lambeq_gen2_2025", "compositional_text2024", "compactifai2024", "tensorized_embedding2019", "tensorgpt2023", "tensorslm2025", "lm_tensor_trains2024", "quantum_self_attention2026", "quantum_attention_vit2024", "qattention_survey2025", "qpsan2026", "cayley_adapter2026"],
         hinweis="Adapter mit log-Breite-Parametern nicht gefunden (QPA: Qubits log2 m, aber Parameter ueber MLP; QuanTA: Parameter nicht log). Diskret/Clifford in LLM-Adaptern: nicht gefunden (alle trainieren kontinuierlich). 'Born als Attention': Neuheit unsicher (Quixer, 2603.03318).",
         grenzen="Suche begrenzt."),
    dict(id="N-BREIT08", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/08_hardware.md", aussage="Clifford-Klassifikator + CDR; Kostenmodell trainiertes Clifford+k-T-Modell (~100 Parameter); Schussrauschen; trainierter Rang vs Hardwarekosten",
         urteil="nicht_gefunden", begriffe=["fehlerminderung", "clifford-naehe", "hardware-rz-virtuell", "amplitudenkodierung"],
         arbeiten=["cdr2021", "cdr_extrapolation2025", "clapton2024", "clifford_twirling2024", "cafqa_ion2024", "mckay2016zgates", "kodierung_uebersicht2026", "amplitude_approx_flach2021", "shot_kodierung2026", "hw_2606_21686"],
         hinweis="CDR nutzt Clifford-NAHE Trainingsschaltungen fuer nicht-Clifford-Ziel; CAFQA/Clapton Clifford fuer VQE-Initialisierung. Als Klassifikator-Modell + CDR: nichts gefunden. Schussrauschen: als Methodik rahmen, nicht als Entdeckung.",
         grenzen="Nur ca. 16 Suchanfragen, Budget erschoepft."),
    dict(id="N-BREIT09", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/09_graphzustaende.md", aussage="Graphzustands-Kernel, MBQC-QML, Bent-Phase vor WHT, Quadratform-Rang als ML-Praediktor",
         urteil="offen", begriffe=["graphzustaende", "mbqc", "clifford-quadratform", "schmidt-rang"],
         arbeiten=["mbqml2024", "mbqcnn2024", "resource_kernel2025", "hein2003schmidt", "schmidt_mass2000", "dehaene2003clifford", "graph_0812_4625"],
         hinweis="Neuheit NICHT bestaetigt, nur 'nicht gefunden bei Suche' (Suche duenn); Bent-Phase vor WHT als Merkmalsschicht nicht gefunden; Rang als ML-Praediktor: nur Hein et al. als Theorie.",
         grenzen="6 Anfragen, einige vom Budget abgewiesen."),
    dict(id="N-BREIT10", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/10_red_team.md", aussage="Red-Team: Benchmarking, Dequantisierung, Etikett quantum-inspired, klassische Nachbarn von Projekt A",
         urteil="gegenbefund", begriffe=["benchmark-qml", "dequantisierung", "quanteninspiriert", "adapter-peft", "kronecker"],
         arbeiten=["bowles2024better", "tang2019", "chia2022sampling", "cotler2021revisiting", "quantum_inspired_survey2023", "quantum_inspired_label2026", "krona2022", "boft2023", "redteam_2604_18837", "redteam_2608_15617", "redteam_2304_04932", "redteam_2111_09079", "redteam_2508_00230"],
         hinweis="KronA und BOFT sind direkte klassische Konkurrenten zur 'QIRE-Kronecker-Drehung mit log2(Breite) Winkeln'. Dequantisierungsrahmen und Benchmarks stuetzen 'Wirkung klassisch'.",
         grenzen="Nur Auszuege ueber Sekundaerseiten."),
    dict(id="N-BREIT11", datum="2026-10-05", datei="INSTITUT/recherche/2026-10-05_breit/11_hardware_effizienz_klassisch.md", aussage="Klassische Effizienz-Nachbarn: Fastfood, Deep Fried, ACDC, QuaRot, SpinQuant",
         urteil="bekannt", begriffe=["strukturierte-schichten", "quantisierung-ternaer", "hadamard-walsh"],
         arbeiten=["le2013fastfood", "yang2015deepfried", "moczulski2016acdc", "quarot2024", "spinquant2024"],
         hinweis="Siehe N-STRUKTUR.", grenzen="IDs mit [?] markiert."),
]

# Kurzbeschreibungen/Synonyme fuer die wichtigsten Begriffe (Rest wird automatisch ergaenzt)
BEGRIFFE = {
    "born-auslese": ("Quadratische Auslese |psi|^2 (Born-Regel) statt linearer Auslese", ["Born-Regel", "Born rule", "|psi|^2", "quadratische Auslese", "Betragsquadrat"]),
    "clifford-initialisierung": ("Clifford-Winkel als Startpunkt vor dem Training (CAFQA-Genre)", ["Clifford init", "Clifford-Start", "warm start Clifford", "CAFQA"]),
    "clifford-endmodell": ("Reine Clifford-Schaltung als fertiges Klassifikationsmodell", ["Clifford-Klassifikator", "0 T-Gatter", "stabilizer classifier"]),
    "clifford-suche-diskret": ("Diskrete Suche (SA/Bayes) ueber Clifford-Winkel", ["Simulated Annealing Clifford", "diskrete Winkel"]),
    "magie-kompression": ("Magie (Zahl Nicht-Clifford-Winkel) als Kompressionsmass; Rest auf k*pi/2 runden", ["Magie-Budget", "post-hoc Clifford-Rundung", "T-Budget"]),
    "magie-konzentration": ("Wenige Magiewinkel tragen den Nutzen (G(k), M50, M90)", ["magic concentration", "M50", "M90"]),
    "magie-dosis": ("Genauigkeit gegen Zahl Nicht-Clifford-Gatter", ["Dosis-Wirkung Magie", "T-count vs accuracy"]),
    "magiebedarf-praediktor": ("Vorhersage des Magiebedarfs einer Aufgabe (SRE, Generalisierungsluecke, Schmidt-Rang)", ["Magiebedarf", "magic requirement"]),
    "hybrid-kaskade": ("Kaskade Clifford-Stufe -> magische Stufe nach T-Zahl je Bild", ["early exit", "Kaskade", "BranchyNet"]),
    "sre": ("Stabilizer-Renyi-Entropie als Magiemass", ["stabilizer Renyi entropy", "SRE", "Nichtstabilizerness"]),
    "t-zaehlung": ("T-Zahl/T-Count als Kostenmass (fehlertolerant)", ["T count", "T-Gatter", "Gate-Synthese"]),
    "klassische-simulierbarkeit": ("Klassische Simulierbarkeit von (Clifford-)Schaltungen und QML-Modellen", ["Gottesman-Knill", "dequantization", "Surrogat"]),
    "dequantisierung": ("Klassische Ersetzbarkeit quantenmechanischer ML-Modelle/Algorithmen", ["dequantization", "quantum-inspired classical", "Surrogat"]),
    "strukturierte-schichten": ("Strukturierte Matrizen statt dichter Schichten (Fastfood, Butterfly, Monarch, ACDC)", ["Fastfood", "Butterfly", "Monarch", "Hadamard*Diagonal", "structured matrices"]),
    "hadamard-walsh": ("Walsh-Hadamard-Transformation/-Schichten", ["WHT", "FWHT", "Walsh", "Hadamard-Transformation"]),
    "quadrat-aktivierung": ("Quadrat (x^2, ReLU^2) als Aktivierung/Auslese", ["squared ReLU", "ReLU2", "Quadrat", "|z|^2"]),
    "zufallsmerkmale-opu": ("Optische Zufallsprojektion + |.|^2 (OPU-Linie)", ["OPU", "random features", "optical processing unit"]),
    "adapter-peft": ("Parametereffiziente Feinabstimmung/Adapter (LoRA, OFT, BOFT, KronA, Quantum-PEFT)", ["LoRA", "PEFT", "Adapter"]),
    "quanten-peft": ("Quanteninspirierte/-gestuetzte Adapter (Quantum-PEFT, QuanTA, QuIC, QPA, QTHA)", ["Quantum-PEFT", "QuanTA", "QuIC", "QPA"]),
    "information-pro-schuss": ("Information I(Klasse; 1 Schuss) bzw. Bit pro Schuss", ["accessible information", "bits per shot", "Einzelschuss"]),
    "schusszahl": ("Schusszahl/Messbudget und Genauigkeit", ["shots", "shot noise", "Schussrauschen", "Marge"]),
    "holevo": ("Holevo-/Fano-/Chernoff-Grenzen der Auslese", ["Holevo bound", "Fano", "Chernoff"]),
    "amplitudenkodierung": ("Amplitudenkodierung und ihre Kosten", ["amplitude encoding", "Zustandspraeparation"]),
    "zustandspraeparation": ("Zustandspraeparation/Datenladen, T-/CNOT-Kosten", ["state preparation", "Datenladen", "QRAM"]),
    "approximatives-laden": ("Approximatives Laden (flache Schaltungen)", ["approximate encoding"]),
    "skalierungsgesetze": ("Skalierungsgesetze (Parameter/Daten/Lagen)", ["scaling law", "Chinchilla", "Potenzgesetz"]),
    "lie-algebra": ("Dynamische Lie-Algebra, effektive Dimension, Ueberparametrisierung", ["DLA", "overparametrization"]),
    "trainierbarkeit": ("Trainierbarkeit/Barren Plateaus", ["barren plateau", "trainability"]),
    "quantisierung-ternaer": ("Ternaere/binaere Gewichte, Quantisierung (BitNet, BNN, TWN, QuaRot)", ["BitNet", "ternaer", "1.58 bit"]),
    "tensornetz-kompression": ("Tensornetz-Kompression von Modellen (MPS/MPO/TT)", ["MPS", "MPO", "tensor train", "CompactifAI"]),
    "tensornetz": ("Tensornetze allgemein (MPS)", ["MPS", "matrix product state"]),
    "reservoir-computing": ("Quanten-Reservoir/Extreme-Learning-Machine", ["QRC", "QELM", "Eigentasks"]),
    "benchmark-qml": ("Benchmarking-Kritik QML (klassisch schlaegt Quanten)", ["Better than classical", "benchmark"]),
    "quantenvorteil": ("Quantenvorteil-Debatte", ["quantum advantage"]),
    "quanten-nlp": ("Quanten-Sprachverarbeitung/-Sprachmodelle", ["QNLP", "lambeq", "Quixer"]),
    "graphzustaende": ("Graphzustaende/MBQC/GF(2)-Quadratformen", ["graph state", "MBQC"]),
    "clifford-quadratform": ("Quadratische Form ueber GF(2) als Clifford-Darstellung", ["Bruhat", "quadratic form", "CZ-Maske"]),
    "kronecker": ("Kronecker-Struktur in Adaptern", ["KronA", "LoKr", "Kronecker-Drehung"]),
    "butterfly": ("Butterfly-Faktorisierung", ["butterfly", "Givens"]),
    "unitaer": ("Unitaere/orthogonale Parametrisierung (Cayley, Givens)", ["Cayley", "orthogonal"]),
    "namensverwechslung": ("Clifford-ALGEBREN/Hadamard-PRODUKT: Namensverwechslung", ["Clifford algebra", "Hadamard product"]),
    "hadamard-produkt-verwechslung": ("Hadamard-Produkt (elementweise) nicht mit Hadamard-Transformation verwechseln", ["HadaNet", "Hadamard product"]),
    "statistik-methodik": ("Methodik/Pitfalls/Neuheitspruefung", ["pitfalls", "OpenNovelty"]),
}

# Titel stammen nicht (vollstaendig) aus den Repo-Texten, sondern wurden vom Katalogisierer ergaenzt
TITEL_AUS_WISSEN = {
    "ross_selinger2014", "schuld2021encoding", "bowles2024better", "blier2018", "frankle2019lottery", "li2018intrinsic",
    "aghajanyan2021", "hoffmann2022chinchilla", "han2016deepcompression", "dao2022monarch", "chen2022pixelfly",
    "dao2019butterfly", "kaleidoscope2020", "sindhwani2015structured", "so2021primer", "ba2022onestep",
    "perezsalinas2020reupload", "caro2022generalisierung", "boft2023", "saade2016opu", "ohana2020opu_kerne",
    "hu2023eigentasks", "banchi2021qib", "chen2022speicher", "dehaene2003clifford", "hein2003schmidt", "shende2006",
    "cdr2021", "huang2020shadows", "aaronson2017shadow", "brassard2000amplitude", "buhrman2001fingerprint",
    "audenaert2007chernoff", "gu2024pseudomagie", "bravyi2016gosset", "schreiber2023surrogat", "shin2024tn_dequant",
    "cotler2021revisiting", "schuld_killoran2022", "stoudenmire2016", "landman2023rff",
}


# ---------------------------------------------------------------------------------------------
# BIB_EXTRA (R5.4, 14.11.2026): vollstaendige BibTeX-Angaben, geprueft per arXiv-API, Crossref (DOI)
# und Verlags-/Proceedings-Seiten. Schluessel: Eintrag-Key. Felder: typ (article/inproceedings/book/misc),
# author (Voll-Namen "Nachname, Vorname and ..."), journal/booktitle, volume, number, pages, publisher,
# year (falls abweichend), doi, isbn, eprint (falls im Haupteintrag keine arXiv-ID steht), url,
# pruefen (Liste offener Punkte -> Kommentar "% zu pruefen"), verifiziert (True: Titel/Autoren geprueft).
# ---------------------------------------------------------------------------------------------
BIB_EXTRA = {
    "viazovska2017": dict(typ="article", author="Viazovska, Maryna", journal="Annals of Mathematics", volume="185", number="3",
        pages="991--1015", doi="10.4007/annals.2017.185.3.7", verifiziert=True),
    "nielsenchuang2010": dict(typ="book", author="Nielsen, Michael A. and Chuang, Isaac L.", publisher="Cambridge University Press",
        edition="10th Anniversary", isbn="9781107002173", doi="10.1017/CBO9780511976667", verifiziert=True, kein_arxiv=True,
        pruefen=["Jahr: 10th Anniversary Edition erschien 2010 (Crossref nennt 2012 fuer die Online-Ausgabe); gedruckte Auflage vor dem Zitat pruefen"]),
    "chee2023quip": dict(typ="inproceedings", author="Chee, Jerry and Cai, Yaohui and Kuleshov, Volodymyr and De Sa, Christopher M.",
        booktitle="Advances in Neural Information Processing Systems 36 (NeurIPS 2023)", verifiziert=True,
        url="https://proceedings.neurips.cc/paper_files/paper/2023/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract.html",
        pruefen=["Seitenzahlen der Proceedings nicht geprueft", "Vorname von De Sa als 'Christopher M.' nicht geprueft (arXiv: 'Christopher De Sa')"]),
    "tseng2024quipsharp": dict(typ="inproceedings", author="Tseng, Albert and Chee, Jerry and Sun, Qingyao and Kuleshov, Volodymyr and De Sa, Christopher",
        booktitle="Proceedings of the 41st International Conference on Machine Learning (ICML 2024)", series="Proceedings of Machine Learning Research",
        volume="235", pages="48630--48656", url="https://proceedings.mlr.press/v235/tseng24a.html", verifiziert=True),
    "huang2022quantumadvantage": dict(typ="article",
        author="Huang, Hsin-Yuan and Broughton, Michael and Cotler, Jordan and Chen, Sitan and Li, Jerry and Mohseni, Masoud and Neven, Hartmut and Babbush, Ryan and Kueng, Richard and Preskill, John and McClean, Jarrod R.",
        journal="Science", volume="376", number="6598", pages="1182--1186", doi="10.1126/science.abn7293", verifiziert=True),
    "cotler2021revisiting": dict(typ="misc", author="Cotler, Jordan and Huang, Hsin-Yuan and McClean, Jarrod R.", verifiziert=True,
        pruefen=["Venue: keine Zeitschriften-/Konferenzfassung gefunden (arXiv-API ohne journal_ref, Crossref-Suche leer); nur Preprint zitieren"]),
    "jafari_cvnn": None,
    "cvnn_kopf2026": dict(typ="misc", author="Jafari, Akbar Anbar and Ozcinar, Cagri and Anbarjafari, Gholamreza", verifiziert=True,
        pruefen=["Venue: nur arXiv-Preprint gefunden (v1 vom 17.02.2026); Erscheinen vor Abgabe pruefen",
                 "Name 'Akbar Anbar Jafari' laut arXiv-API; im Text 'Jafari u. a.' beibehalten"]),
    "yu2016sorf": dict(typ="inproceedings", author="Yu, Felix X. and Suresh, Ananda Theertha and Choromanski, Krzysztof M. and Holtmann-Rice, Daniel N. and Kumar, Sanjiv",
        booktitle="Advances in Neural Information Processing Systems 29 (NIPS 2016)", pages="1975--1983",
        url="https://papers.neurips.cc/paper_files/paper/2016/hash/53adaf494dc89ef7196d73636eb2451b-Abstract.html", verifiziert=True,
        pruefen=["Seitenzahlen 1975--1983 nur aus Sekundaerquelle (MLAnthology), nicht auf der offiziellen Proceedings-Seite gesehen",
                 "Vornamen-Mittelinitialen (Xinnan, M., N.) nicht geprueft"]),
    "born_text_2022": dict(typ="inproceedings", author="Guidotti, Emanuele and Ferrara, Alfio",
        booktitle="Advances in Neural Information Processing Systems 35 (NeurIPS 2022)",
        url="https://proceedings.neurips.cc/paper_files/paper/2022/hash/c88d0c9bea6230b518ce71268c8e49e0-Abstract.html", verifiziert=True, kein_arxiv=True,
        pruefen=["Seiten 30990--31001 nur aus Sekundaerquelle (GitHub bornrule), nicht geprueft", "keine arXiv-Fassung gefunden"]),
    "tang2019": dict(typ="inproceedings", author="Tang, Ewin", booktitle="Proceedings of the 51st Annual ACM SIGACT Symposium on Theory of Computing (STOC 2019)",
        pages="217--228", publisher="ACM", year="2019", doi="10.1145/3313276.3316310", verifiziert=True),
    "chia2022sampling": dict(typ="article", author="Chia, Nai-Hui and Gily{\\'e}n, Andr{\\'a}s and Li, Tongyang and Lin, Han-Hsuan and Tang, Ewin and Wang, Chunhao",
        journal="Journal of the ACM", volume="69", number="5", pages="1--72", year="2022", doi="10.1145/3549524", verifiziert=True,
        pruefen=["Konferenzfassung: STOC 2020, S. 387--400, doi 10.1145/3357713.3384314"]),
    "dequant_stoc2022": dict(typ="inproceedings", author="Gharibian, Sevag and Le Gall, Fran{\\c{c}}ois",
        booktitle="Proceedings of the 54th Annual ACM SIGACT Symposium on Theory of Computing (STOC 2022)", pages="19--32", publisher="ACM",
        doi="10.1145/3519935.3519991", eprint="2111.09079", verifiziert=True,
        pruefen=["Journalfassung: SIAM J. Comput. 52(4), 1009--1038 (2023), doi 10.1137/22M1513721; Schluessel redteam_2111_09079 ist dieselbe Arbeit (arXiv-ID dort)"]),
    "redteam_2111_09079": dict(typ="article", author="Gharibian, Sevag and Le Gall, Fran{\\c{c}}ois", journal="SIAM Journal on Computing",
        volume="52", number="4", pages="1009--1038", year="2023", doi="10.1137/22M1513721", verifiziert=True),
    "chen2022speicher": dict(typ="inproceedings", author="Chen, Sitan and Cotler, Jordan and Huang, Hsin-Yuan and Li, Jerry",
        booktitle="2021 IEEE 62nd Annual Symposium on Foundations of Computer Science (FOCS)", pages="574--585", publisher="IEEE", year="2022",
        doi="10.1109/FOCS52979.2021.00063", verifiziert=True),
    "aaronson2004chp": dict(typ="article", author="Aaronson, Scott and Gottesman, Daniel", journal="Physical Review A", volume="70", number="5",
        pages="052328", year="2004", doi="10.1103/PhysRevA.70.052328", verifiziert=True),
    "stoudenmire2016": dict(typ="inproceedings", author="Stoudenmire, E. Miles and Schwab, David J.",
        booktitle="Advances in Neural Information Processing Systems 29 (NIPS 2016)", pages="4799--4807", verifiziert=True,
        pruefen=["Seitenende 4807 nicht geprueft (arXiv journal_ref nennt nur Beginn 4799)"]),
    "gottesman1998": dict(typ="inproceedings", author="Gottesman, Daniel",
        booktitle="Group22: Proceedings of the XXII International Colloquium on Group Theoretical Methods in Physics", pages="32--43",
        publisher="International Press", year="1999", verifiziert=True,
        pruefen=["Preprint 1998 (quant-ph/9807006), Proceedings-Band 1999"]),
    "landman2023rff": dict(typ="misc", author="Landman, Jonas and Thabet, Slimane and Dalyac, Constantin and Mhiri, Hela and Kashefi, Elham", verifiziert=True,
        pruefen=["Venue 'ICLR 2023' laut Recherche, nicht geprueft"]),
    "le2013fastfood": dict(typ="misc", author="Le, Quoc Viet and Sarl{\\'o}s, Tam{\\'a}s and Smola, Alexander Johannes", verifiziert=True,
        pruefen=["Venue ICML 2013 (PMLR 28) und Seiten nicht per Web geprueft; arXiv-Fassung vom 2014"]),
    "yang2015deepfried": dict(typ="misc", author="Yang, Zichao and Moczulski, Marcin and Denil, Misha and de Freitas, Nando and Smola, Alex and Song, Le and Wang, Ziyu", verifiziert=True,
        pruefen=["Venue ICCV 2015 nicht per Web geprueft"]),
    "moczulski2016acdc": dict(typ="misc", author="Moczulski, Marcin and Denil, Misha and Appleyard, Jeremy and de Freitas, Nando", verifiziert=True,
        pruefen=["Venue ICLR 2016 nicht per Web geprueft"]),
    "dao2022monarch": dict(typ="misc", author="Dao, Tri and Chen, Beidi and Sohoni, Nimit and Desai, Arjun and Poli, Michael and Grogan, Jessica and Liu, Alexander and Rao, Aniruddh and Rudra, Atri and R{\\'e}, Christopher", verifiziert=True,
        pruefen=["Venue ICML 2022 nicht per Web geprueft"]),
    "saade2016opu": dict(typ="inproceedings", author="Saade, Alaa and Caltagirone, Francesco and Carron, Igor and Daudet, Laurent and Dr{\\'e}meau, Ang{\\'e}lique and Gigan, Sylvain and Krzakala, Florent",
        booktitle="2016 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)", pages="6215--6219", doi="10.1109/ICASSP.2016.7472872",
        verifiziert=True, titel="Random Projections through multiple optical scattering: Approximating kernels at the speed of light"),
    "ohana2020opu_kerne": dict(typ="inproceedings", author="Ohana, Ruben and Wacker, Jonas and Dong, Jonathan and Marmin, S{\\'e}bastien and Krzakala, Florent and Filippone, Maurizio and Daudet, Laurent",
        booktitle="ICASSP 2020 - 2020 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)", doi="10.1109/ICASSP40776.2020.9053272",
        verifiziert=True, titel="Kernel computations from large-scale random features obtained by Optical Processing Units"),
    "so2021primer": dict(typ="misc", author="So, David R. and Ma{\\'n}ke, Wojciech and Liu, Hanxiao and Dai, Zihang and Shazeer, Noam and Le, Quoc V.", verifiziert=True,
        pruefen=["Venue (NeurIPS 2021) nicht per Web geprueft"]),
    "quarot2024": dict(typ="misc", author="Ashkboos, Saleh and Mohtashami, Amirkeivan and Croci, Maximilian L. and Li, Bo and Cameron, Pashmina and Jaggi, Martin and Alistarh, Dan and Hoefler, Torsten and Hensman, James", verifiziert=True,
        pruefen=["Venue NeurIPS 2024 nicht per Web geprueft"]),
    "spinquant2024": dict(typ="misc", author="Liu, Zechun and Zhao, Changsheng and Fedorov, Igor and Soran, Bilge and Choudhary, Dhruv and Krishnamoorthi, Raghuraman and Chandra, Vikas and Tian, Yuandong and Blankevoort, Tijmen", verifiziert=True,
        pruefen=["Venue (ICLR 2025?) nicht geprueft"]),
}
BIB_EXTRA.update({
    'frantar2023gptq': dict(typ='inproceedings', author='Frantar, Elias and Ashkboos, Saleh and Hoefler, Torsten and Alistarh, Dan', verifiziert=True, booktitle='International Conference on Learning Representations (ICLR 2023)'),
    'xiao2023smoothquant': dict(typ='inproceedings', author='Xiao, Guangxuan and Lin, Ji and Seznec, Mickael and Wu, Hao and Demouth, Julien and Han, Song', verifiziert=True, booktitle='Proceedings of the 40th International Conference on Machine Learning (ICML 2023)', series='Proceedings of Machine Learning Research', volume='202', pages='38087--38099'),
    'dettmers2022llmint8': dict(typ='inproceedings', author='Dettmers, Tim and Lewis, Mike and Belkada, Younes and Zettlemoyer, Luke', verifiziert=True, booktitle='Advances in Neural Information Processing Systems 35 (NeurIPS 2022)'),
    'zhang2023h2o': dict(typ='inproceedings', author='Zhang, Zhenyu and Sheng, Ying and Zhou, Tianyi and Chen, Tianlong and Zheng, Lianmin and Cai, Ruisi and Song, Zhao and Tian, Yuandong and Ré, Christopher and Barrett, Clark and Wang, Zhangyang and Chen, Beidi', verifiziert=True, booktitle='Advances in Neural Information Processing Systems 36 (NeurIPS 2023)'),
    'drineas2006matrixmult': dict(typ='article', author='Drineas, Petros and Kannan, Ravi and Mahoney, Michael W.', verifiziert=True, journal='SIAM Journal on Computing', volume='36', number='1', pages='132--157', doi='10.1137/S0097539704442684', kein_arxiv=True),
    'needell2016sgd': dict(typ='article', author='Needell, Deanna and Srebro, Nathan and Ward, Rachel', verifiziert=True, journal='Mathematical Programming', volume='155', number='1--2', pages='549--573', doi='10.1007/s10107-015-0864-7'),
    'zhao2015importance': dict(typ='inproceedings', author='Zhao, Peilin and Zhang, Tong', verifiziert=True, booktitle='Proceedings of the 32nd International Conference on Machine Learning (ICML 2015)', series='Proceedings of Machine Learning Research', volume='37', pages='1--9', titel='Stochastic Optimization with Importance Sampling for Regularized Loss Minimization', pruefen=['arXiv-Fassung traegt den kuerzeren Titel']),
    'leviathan2023speculative': dict(typ='inproceedings', author='Leviathan, Yaniv and Kalman, Matan and Matias, Yossi', verifiziert=True, booktitle='Proceedings of the 40th International Conference on Machine Learning (ICML 2023)', series='Proceedings of Machine Learning Research', volume='202', pages='19274--19286'),
    'chen2023speculativesampling': dict(typ='misc', author='Chen, Charlie and Borgeaud, Sebastian and Irving, Geoffrey and Lespiau, Jean-Baptiste and Sifre, Laurent and Jumper, John', verifiziert=True),
    'molchanov2017pruning': dict(typ='inproceedings', author='Molchanov, Pavlo and Tyree, Stephen and Karras, Tero and Aila, Timo and Kautz, Jan', verifiziert=True, booktitle='International Conference on Learning Representations (ICLR 2017)'),
    'molchanov2019importance': dict(typ='inproceedings', author='Molchanov, Pavlo and Mallya, Arun and Tyree, Stephen and Frosio, Iuri and Kautz, Jan', verifiziert=True, booktitle='IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2019)', pages='11256--11264', doi='10.1109/CVPR.2019.01152'),
    'sun2024wanda': dict(typ='inproceedings', author='Sun, Mingjie and Liu, Zhuang and Bair, Anna and Kolter, J. Zico', verifiziert=True, booktitle='International Conference on Learning Representations (ICLR 2024)'),
    'teerapittayanon2016branchynet': dict(typ='inproceedings', author='Teerapittayanon, Surat and McDanel, Bradley and Kung, H. T.', verifiziert=True, booktitle='2016 23rd International Conference on Pattern Recognition (ICPR)', pages='2464--2469', doi='10.1109/ICPR.2016.7900006'),
    'panahi2020word2ket': dict(typ='inproceedings', author='Panahi, Aliakbar and Saeedi, Seyran and Arodz, Tom', verifiziert=True, booktitle='International Conference on Learning Representations (ICLR 2020)'),
    'blalock2020pruning': dict(typ='inproceedings', author='Blalock, Davis and Gonzalez Ortiz, Jose Javier and Frankle, Jonathan and Guttag, John', verifiziert=True, booktitle='Proceedings of Machine Learning and Systems 2 (MLSys 2020)'),
    'dehghani2022misnomer': dict(typ='inproceedings', author='Dehghani, Mostafa and Arnab, Anurag and Beyer, Lucas and Vaswani, Ashish and Tay, Yi', verifiziert=True, booktitle='International Conference on Learning Representations (ICLR 2022)'),
    'melis2018evaluation': dict(typ='inproceedings', author='Melis, Gábor and Dyer, Chris and Blunsom, Phil', verifiziert=True, booktitle='International Conference on Learning Representations (ICLR 2018)'),
    'lucic2018gans': dict(typ='inproceedings', author='Lucic, Mario and Kurach, Karol and Michalski, Marcin and Gelly, Sylvain and Bousquet, Olivier', verifiziert=True, booktitle='Advances in Neural Information Processing Systems 31 (NeurIPS 2018)'),
    'dacrema2019progress': dict(typ='inproceedings', author='Ferrari Dacrema, Maurizio and Cremonesi, Paolo and Jannach, Dietmar', verifiziert=True, booktitle='Proceedings of the 13th ACM Conference on Recommender Systems (RecSys 2019)', doi='10.1145/3298689.3347058'),
    'bouthillier2021variance': dict(typ='inproceedings', author='Bouthillier, Xavier and Delaunay, Pierre and Bronzi, Mirko and Trofimov, Assya and Nichyporuk, Brennan and Szeto, Justin and Sepah, Naz and Raff, Edward and Madan, Kanika and Voleti, Vikram and Ebrahimi Kahou, Samira and Michalski, Vincent and Serdyuk, Dmitriy and Arbel, Tal and Pal, Chris and Varoquaux, Gaël and Vincent, Pascal', verifiziert=True, booktitle='Proceedings of Machine Learning and Systems 3 (MLSys 2021)'),
    'agarwal2021precipice': dict(typ='inproceedings', author='Agarwal, Rishabh and Schwarzer, Max and Castro, Pablo Samuel and Courville, Aaron and Bellemare, Marc G.', verifiziert=True, booktitle='Advances in Neural Information Processing Systems 34 (NeurIPS 2021)'),
    'jaiswal2024truth': dict(typ='inproceedings', author='Jaiswal, Ajay and Gan, Zhe and Du, Xianzhi and Zhang, Bowen and Wang, Zhangyang and Yang, Yinfei', verifiziert=True, booktitle='International Conference on Learning Representations (ICLR 2024)'),
    'huang2021powerofdata': dict(typ='article', author='Huang, Hsin-Yuan and Broughton, Michael and Mohseni, Masoud and Babbush, Ryan and Boixo, Sergio and Neven, Hartmut and McClean, Jarrod R.', verifiziert=True, journal='Nature Communications', volume='12', pages='2631', doi='10.1038/s41467-021-22539-9'),
    'rahimi2007randomfeatures': dict(typ='inproceedings', author='Rahimi, Ali and Recht, Benjamin', verifiziert=True, booktitle='Advances in Neural Information Processing Systems 20 (NIPS 2007)', pages='1177--1184', url='https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html', kein_arxiv=True),
    'liu2019rethinking': dict(typ='inproceedings', author='Liu, Zhuang and Sun, Mingjie and Zhou, Tinghui and Huang, Gao and Darrell, Trevor', verifiziert=True, booktitle='International Conference on Learning Representations (ICLR 2019)'),
    'gale2019sparsity': dict(typ='misc', author='Gale, Trevor and Elsen, Erich and Hooker, Sara', verifiziert=True),
    'lipton2018troubling': dict(typ='misc', author='Lipton, Zachary C. and Steinhardt, Jacob', verifiziert=True),
    'dodge2019showyourwork': dict(typ='misc', author='Dodge, Jesse and Gururangan, Suchin and Card, Dallas and Schwartz, Roy and Smith, Noah A.', verifiziert=True, pruefen=['Venue EMNLP-IJCNLP 2019 nicht per Web geprueft']),
    'kaplan2020scaling': dict(typ='misc', author='Kaplan, Jared and McCandlish, Sam and Henighan, Tom and Brown, Tom B. and Chess, Benjamin and Child, Rewon and Gray, Scott and Radford, Alec and Wu, Jeffrey and Amodei, Dario', verifiziert=True),
    'ethayarajh2020utility': dict(typ='inproceedings', author='Ethayarajh, Kawin and Jurafsky, Dan', verifiziert=True, booktitle='Proceedings of EMNLP 2020'),
    'nie2020opinions': dict(typ='inproceedings', author='Nie, Yixin and Zhou, Xiang and Bansal, Mohit', verifiziert=True, booktitle='Proceedings of EMNLP 2020'),
    'dettmers2023fourbit': dict(typ='misc', author='Dettmers, Tim and Zettlemoyer, Luke', verifiziert=True, pruefen=['Konferenzfassung (ICML 2023) nicht per Web geprueft']),
    'lin2024awq': dict(typ='inproceedings', author='Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and Chen, Wei-Ming and Wang, Wei-Chen and Xiao, Guangxuan and Dang, Xingyu and Gan, Chuang and Han, Song', verifiziert=True, booktitle='Proceedings of Machine Learning and Systems 6 (MLSys 2024)'),
    'pearce2024reconciling': dict(typ='misc', author='Pearce, Tim and Song, Jinyeop', verifiziert=True),
    'porian2024discrepancies': dict(typ='inproceedings', author='Porian, Tomer and Wortsman, Mitchell and Jitsev, Jenia and Schmidt, Ludwig and Carmon, Yair', verifiziert=True, booktitle='Advances in Neural Information Processing Systems 37 (NeurIPS 2024)'),
    'liu2025teal': dict(typ='inproceedings', author='Liu, James and Ponnusamy, Pragaash and Cai, Tianle and Guo, Han and Kim, Yoon and Athiwaratkun, Ben', verifiziert=True, booktitle='International Conference on Learning Representations (ICLR 2025)'),
    'singh2026certifying': dict(typ='misc', author='Singh, Amogh', verifiziert=True),
    'knopov2026equivalence': dict(typ='misc', author='Knopov, Dmytro and Shvai, Nadiya', verifiziert=True),
    'le2013fastfood': dict(typ='inproceedings', author="Le, Quoc and Sarl{\\'o}s, Tam{\\'a}s and Smola, Alex", verifiziert=True, booktitle='Proceedings of the 30th International Conference on Machine Learning (ICML 2013)', series='Proceedings of Machine Learning Research', volume='28', number='3', pages='244--252', url='https://proceedings.mlr.press/v28/le13.html', pruefen=["eprint 1408.3060 ist die laengere arXiv-Fassung mit dem Titel 'Fastfood: Approximate Kernel Expansions in Loglinear Time'"]),
    'quarot2024': dict(typ='inproceedings', author='Ashkboos, Saleh and Mohtashami, Amirkeivan and Croci, Maximilian L. and Li, Bo and Cameron, Pashmina and Jaggi, Martin and Alistarh, Dan and Hoefler, Torsten and Hensman, James', booktitle='Advances in Neural Information Processing Systems 37 (NeurIPS 2024)', doi='10.52202/079017-3180', verifiziert=True),
    'spinquant2024': dict(typ='inproceedings', author='Liu, Zechun and Zhao, Changsheng and Fedorov, Igor and Soran, Bilge and Choudhary, Dhruv and Krishnamoorthi, Raghuraman and Chandra, Vikas and Tian, Yuandong and Blankevoort, Tijmen', booktitle='International Conference on Learning Representations (ICLR 2025)', verifiziert=True),
    'liu2024kivi': dict(typ='inproceedings', author='Liu, Zirui and Yuan, Jiayi and Jin, Hongye and Zhong, Shaochen and Xu, Zhaozhuo and Braverman, Vladimir and Chen, Beidi and Hu, Xia', booktitle='Proceedings of the 41st International Conference on Machine Learning (ICML 2024)', series='Proceedings of Machine Learning Research', volume='235', pages='32332--32344', url='https://proceedings.mlr.press/v235/liu24bz.html', verifiziert=True),
    'pfister2024llammlein': dict(typ='inproceedings', author='Pfister, Jan and Wunderle, Julia and Hotho, Andreas', booktitle='Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)', pages='2227--2246', year='2025', doi='10.18653/v1/2025.acl-long.111', verifiziert=True),
})
BIB_EXTRA = {k: v for k, v in BIB_EXTRA.items() if v}
