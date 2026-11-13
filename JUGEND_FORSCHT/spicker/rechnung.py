"""Rechnung für den Spicker: Wann wäre eine QIRE-Mischung auf echter Quantenhardware billiger?

Teil 1: Qiskit prüft, dass die Schaltung H^n · CZ-Vorzeichen · H^n dasselbe tut wie die
         klassische Fastfood-Mischung (Hadamard · Diagonale · Hadamard) und zählt Gatter.
Teil 2: Kostenmodell klassisch (FWHT, dicht) gegen quantenartig (Laden + Mischen + Schüsse).
Teil 3: Mindestzahl an Schüssen aus der gemessenen Information pro Schuss (I-046-v2) per Fano.
Keine Mess-Seeds, kein vorregistrierter Lauf; reine Rechnung.
"""
import json, math
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector

rng = np.random.default_rng(950)  # Tuning-Seed
erg = {}

# ---------- Teil 1: Schaltung = klassische Rechnung ----------
n = 4; N = 2 ** n
x = rng.normal(size=N); x /= np.linalg.norm(x)          # "Bild" als Amplituden
paare = [(0, 1), (1, 2), (2, 3), (0, 3)]                 # CZ-Paare -> Vorzeichen (-1)^(x_i x_j)
qc = QuantumCircuit(n)
qc.initialize(x, range(n))
qc.h(range(n))
for i, j in paare:
    qc.cz(i, j)
qc.h(range(n))
psi = Statevector(qc).data

# klassisch: H · D · H mit normierter Hadamard-Matrix
H = np.array([[1]])
for _ in range(n):
    H = np.kron(H, np.array([[1, 1], [1, -1]])) / math.sqrt(2)
d = np.ones(N)
for k in range(N):
    bits = [(k >> q) & 1 for q in range(n)]              # Qiskit: Bit q = Qubit q
    d[k] = (-1) ** sum(bits[i] * bits[j] for i, j in paare)
z = H @ (d * (H @ x))
erg["teil1"] = {
    "n_qubits": n, "N": N,
    "max_abweichung": float(np.max(np.abs(psi - z))),
    "gatter_mischung": {"H": 2 * n, "CZ": len(paare)},
    "born_p_summe": float(np.sum(np.abs(psi) ** 2)),
}
# Schüsse: Häufigkeiten nähern |z|^2 an
p = np.abs(z) ** 2
for S in (10, 100, 1000, 10000):   # mittlerer größter Fehler über 200 Wiederholungen
    f = [np.max(np.abs(rng.multinomial(S, p) / S - p)) for _ in range(200)]
    erg["teil1"][f"fehler_S{S}"] = float(np.mean(f))
# Laden eines beliebigen Vektors: Gatterzahl nach Transpilieren
lade = QuantumCircuit(n); lade.initialize(x, range(n))
t = transpile(lade, basis_gates=["cx", "u"], optimization_level=1)
erg["teil1"]["laden_cx"] = int(t.count_ops().get("cx", 0))

# ---------- Teil 2: Kostenmodell ----------
S = 100  # Schüsse (typisch, I-040-v2 nutzt S = 10/30/100)
zeilen = []
for n in (8, 10, 16, 20, 30):
    N = 2 ** n
    dicht = N * N                       # dichte Matrix: N^2 Multiplikationen
    fwht = N + 2 * N * n                # Eingabe lesen (N) + zwei FWHT je N*log2 N Additionen
    misch_q = 2 * n + n * (n - 1) // 2  # 2n Hadamard + höchstens n(n-1)/2 CZ
    laden_beliebig = 2 * N              # beliebigen Vektor laden: ~2N Gatter (Größenordnung)
    laden_qram = n                      # Idealfall: Daten schon quantenartig/QRAM, ~log N
    zeilen.append({
        "n": n, "N": N, "dicht": dicht, "fwht_klassisch": fwht,
        "q_pro_schuss_mischen": misch_q,
        "q_gesamt_laden_beliebig": S * (laden_beliebig + misch_q),
        "q_gesamt_quantendaten": S * (laden_qram + misch_q),
        # Gleichstand (Laden beliebig): S* = fwht / (2N + misch_q) ≈ n + 1/2
        "S_gleichstand": fwht / (laden_beliebig + misch_q),
    })
erg["teil2"] = {"S": S, "zeilen": zeilen}

# ---------- Teil 3: Schüsse aus Information pro Schuss (I-046-v2, LABORBUCH 28.10.) ----------
def h2(q): return -q * math.log2(q) - (1 - q) * math.log2(1 - q)
K = 10; Pe = 0.10
I_noetig = math.log2(K) - h2(Pe) - Pe * math.log2(K - 1)   # Fano
basen = {"Identität (fest)": 0.360, "Haar-Mischung (fest)": 0.162,
         "Fastfood gelernt λ=1 (384 P.)": 0.335, "voll gelernt λ=1 (32 640 P.)": 0.614}
erg["teil3"] = {"K": K, "Pe": Pe, "I_noetig_bit": I_noetig,
                "min_schuesse": {k: math.ceil(I_noetig / v) for k, v in basen.items()},
                "I_pro_schuss": basen}
json.dump(erg, open(__file__.replace("rechnung.py", "rechnung.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(erg, indent=1, ensure_ascii=False))
