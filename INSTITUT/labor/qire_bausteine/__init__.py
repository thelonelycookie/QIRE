"""QIRE-Werkbank (Phase 1, PLAN_2026-12-10_gesamt): wiederverwendbare Bausteine mit Unit-Tests.

Module:
  born_sampling   – Längenquadrat-(Born-)Ziehen für Matmul, Gradienten, Beispiele
  rotation_quant  – Hadamard-/Zufallsdrehung + Quantisierer (2/3/4 Bit, Bytezählung)
  fwht            – schnelle Walsh-Hadamard-Transformation (numpy, torch, C-Kern)
  lagen           – Struktur-Lagen (Fastfood, z², Born-Softmax, Floquet-Teilung)
  lm_gestell      – kleines Byte-LM-Prüfgestell (Spekulation, Frühausstieg, MoE-Router)
  pruefstand      – gemeinsames Prüfstand-Gerüst nach Bewertungsprotokoll v2
"""
