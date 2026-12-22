
## lm_gestell (Byte-LM-Prüfgestell, Cluster 1 und 3)
- `MiniLM(MiniKonfig)`: Byte-Vokabular, FFN `dicht|fastfood|niedrigrang|moe`, Aktivierung `gelu|z2`, Frühausstiegs-Kopf je Lage (`forward_alle`). Zählung: `flops_lage`, `bytes_je_token(bits)`, `param_aktiv_lage`.
- `MoEFFN`: Top-k, Router `softmax|born` (p ~ z²+eps); `param_aktiv`, `bytes_je_token`; `token_pro_s_schaetzung(bytes, GB/s)` (Pi-Bandbreitenmodell).
- Spekulativ: `entwurf`, `pruefen`, `spek_schritt` (exakt p-verteilt), `spekulativ_erzeuge` (Annahmerate), `erwartete_beschleunigung(alpha, gamma, c)` (Leviathan 2023).
- Frühausstieg: `sicherheit(logits, 'softmax'|'born')`, `fruehausstieg_lage/_flops/_bewerte` (Köpfe mitgezählt, Ersparnis kann negativ sein).
- `quantisiere_modell(modell, quant_fn)`: alle `nn.Linear` (optional Einbettung) über `W -> W_hat`; `quant_gleichmaessig(bits)` als Platzhalter bis `rotation_quant`.
- Bewertung: `bpc`, `bpc_aus_logits`, `token_pro_s_messung`; Daten: `lade_bytes(klein)` (UD_German-GSD). Test: `tests/bausteine/test_lm_gestell.py` (8 Tests, ca. 5 s).

## fwht.py und lagen.py (Fastfood-Bausteine)

- **fwht.py**: `fwht_numpy`, `fwht_torch` (batchfähig, Autograd, 1/√n), `fwht_c` (C-Kern `c/fwht.c`: int16/int32/float32, nur Add/Sub, optional fusionierte ±1-Diagonale, OpenMP über Batch; Bau bei Bedarf mit `gcc -O3 -march=native`, auf ARM `-mcpu=native`; ohne gcc Fallback auf numpy, `QIRE_FWHT_OHNE_C=1` schaltet ab). `benchmark(n, batch, threads)` liefert ms für numpy/torch/C/dichte Matmul plus Zählungen. Ganzzahl-Überlauf: int16 ab |x|·n ≥ 2^15 (modulo).
  Mikro-Messung (1 Thread, Batch 256, dieser Container): n=1024: C 0,29 ms, torch 2,2 ms, dichte Matmul 3,4 ms; n=4096: C 1,7 ms, torch 17 ms, dichte Matmul 66 ms.
- **lagen.py**: `FastfoodLage` (S H G Π H B, oder Variante `hdhd` = I-044-Ks, bitgleich zu `struktur_gross.Fastfood`), `Z2Aktivierung`, `BornSoftmax` (stabilisiert, `log=True` für NLL), `StrukturKopf` (wie I-044-v4 Ks, 49.162 Parameter bei 1024→4096→10; `.breit`/`.kopf` wie `struktur_tief.Netz`), `FloquetStapel` (P27, ein Gewichtssatz, periodische Vorzeichen/Permutation), `BitCliffordLage` (D8/W04, Vorzeichen-Eingang, `popcount_referenz`). Jede Lage: `zaehlung()` → parameter, bytes, ideale_ops, matmul_flops (+ Zusatzfeld `dicht_aequivalent`); Definitionen im Modul-Docstring (matmul_flops = wirklich laufende Matmuls, bei Schmetterlingen 0).
- Tests: `tests/bausteine/test_fwht.py`, `tests/bausteine/test_lagen.py` (zusammen ca. 10 s).

## born_sampling.py (Längenquadrat-/Born-Ziehen)
- `approx_matmul(A, B, k, verfahren, rotation, seed)`: unverzerrter 1/(k·p)-Schätzer (DKM 2006, Tang 2019); `verfahren` = born | optimal (p~‖a_j‖‖b_j‖) | uniform | born_ohne_zuruecklegen (Horvitz-Thompson, genau k verschiedene) | topk (verzerrt, Basislinie); `rotation` = None | hadamard (Zufallsvorzeichen + WHT, Auffüllen auf 2^m) | zufall_orth. `mit_info=True` liefert Indizes/Gewichte/Multiplikationen.
- Theorie: `theoretische_varianz` (exakte DKM-Formel), `fehlerschranke` (‖A‖_F‖B‖_F/√k), `kohaerenz`, `zaehle_multiplikationen` (Kern, Rotation, Normen getrennt).
- Torch: `born_matmul` / `BornMatmul` (autograd.Function; Rückwärts exakt oder mit `rueckwaerts_k` selbst genähert, TR17). `gradienten_komprimieren` (TR01; `.entpacken()` unverzerrt, `.bytes()`), `beispiel_auswahl` (TR02; potenz 1/2, `mischung` nach Needell 2014, mit/ohne Zurücklegen; Gewichte für den Mittelwert-Gradienten), `beispiel_varianz`.
- Ehrlich: Rotation hilft nur, wenn Ausreißerkanäle in A UND B zusammenfallen; Born schlägt uniform bei schiefen Längen; für dichte flache Vektoren ist der Gradient-Fehler ~√(N/k) für beide. Test: `tests/bausteine/test_born_sampling.py` (19 Tests, ca. 6 s).

## rotation_quant.py (Drehung + Quantisierer + Bytes)
- `Drehung(n, art, seed)` / `drehen(W, art, seed, achse, zurueck)`: art = keine | hadamard (n = k·2^m mit Paley-H_k, sonst ValueError) | kronecker (QuaRot-Stil, ungerader Rest dicht-orthogonal, `hat_voll`) | zufall_orth. `.vor/.zurueck/.matrix/.vorzeichen_bytes/.flops`; W'x' = Wx.
- `quantisieren(W, bits∈{1,1.58,2,3,4,8}, gruppe, symmetrisch, verfahren=rtn|gptq_light(H=XᵀX))` → `Quantisiert` (codes, fp16-Skalen/Nullpunkte, `.Wq`). Echte 2^b Stufen (2 Bit = 4, I-048), 1.58 = ternär.
- Bytes: `bytes_matrix`, `bytes_gesamt` (Codes + Skalen + Nullpunkte + ⌈i/8⌉ Vorzeichen; ternär 5 Trits/Byte; stimmt mit `kompression_bytes.bytes_q_linear` überein).
- `aktivierungen_quantisieren` (L01, je Token/Tensor, optional gedreht), `entropie_bits/entropie_bytes` (V20, Plug-in + Miller-Madow), `fehlermasse` (rel_fro, SQNR, Ausgangsfehler), `kurtosis`. Test: `tests/bausteine/test_rotation_quant.py` (25 Tests, ca. 3 s).

## pruefstand.py (Bewertungsprotokoll v2: Urteil grün/gelb/rot/grau)

Für jeden neuen Test. Regeln stehen im Modul-Docstring; benutzt `labor/statistik.py` und `labor/methodik_next.py`.

- **Lernrate:** Gitter je Arm (≥ 3 Raten, gleich lang), Auswahl nur auf Val, Erweiterung am Rand; bleibt das Beste am Rand: `RandFehler` (mit `rand_fehler=False` Urteil grau).
- **Test:** `fn` liefert `Ergebnis(val, test=<Funktion>)`; die Funktion ruft nur der Prüfstand auf, einmal je (Arm, Punkt, Seed), erst nach dem Tuning.
- **Pflicht-Arme:** `idee`, `basis`, `placebo` (`placebo_von`), `positiv` (wirkt sie nicht → grau), `kontrolle` oder `klein`; optional `positiv_ref`, `kombi` (nur mitgeführt, `b["test"]`).
- **Checkliste (vorab):** `mechanismus` (Text), `heimatregime`, `anwendungsart`, `groesse`, `saettigung` (je `True`). Mindestens 5 Budgetpunkte und 5 Seeds.
- **Kosten:** `methodik_next.zaehlung(...)`, `bytes` und `ideale_ops` (Multiplikationen + Additionen, inkl. Auswahl/Basis/Skalen) sind Pflicht.
- **Seeds:** `modus="erkundung"` nur 950–989; Tuning- und Mess-Seeds getrennt. `modus="messung"` verlangt `freigabe=...` und Seeds außerhalb.
- **Wiederaufnahme:** `ablage=Pfad` (eine Datei je Lauf; bei geändertem Armcode Ablage leeren).
- **Nur auswerten:** `bewerte(rollen, val, test, kosten, checkliste, eps)` geht auch mit vorhandenen Rohzahlen.
- **Grenzen:** ein Datensatz/eine Modellgröße je Aufruf (Skalierungsreihe = mehrere Aufrufe); die Checklisten-Haken setzt der Mensch.

Mini-Beispiel (`INSTITUT` im Pfad, synthetisch):

```python
import math, numpy as np
from labor import methodik_next as MN
from labor.qire_bausteine import pruefstand as P

def arm(name, rolle, bonus=0.0):
    def fn(k, seed, lr):                       # hier: trainieren
        g = 0.5 + 0.02 * math.log2(k) + bonus - 0.01 * math.log10(lr / 3e-3) ** 2
        g += np.random.default_rng([seed, k, sum(map(ord, name))]).normal(0, 0.001)
        return P.Ergebnis(val=g, test=lambda: g)
    return P.Arm(name, rolle, fn, lambda k: MN.zaehlung(100 * k, 100 * k, ideale_ops=200 * k))

basis = arm("basis", "basis")
stand = P.Pruefstand(
    [arm("idee", "idee", 0.05), basis, P.placebo_von(basis), arm("pos", "positiv", 0.1), arm("topk", "kontrolle")],
    punkte=[1, 2, 4, 8, 16], seeds=range(950, 958), tuning_seeds=[980, 981], eps=0.005,
    checkliste=dict(mechanismus="Idee hilft bei ...; widerlegt, wenn ...", heimatregime=True,
                    anwendungsart=True, groesse=True, saettigung=True))
print(P.kurzbericht(stand.lauf()))             # Urteil: grün
```

Test: `tests/bausteine/test_pruefstand.py`.
