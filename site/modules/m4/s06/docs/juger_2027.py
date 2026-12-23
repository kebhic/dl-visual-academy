"""Module 4, séance 4.6 — Juger la prévision de 2027. À relancer quand de nouveaux mois sont publiés.
python juger_2027.py [fichier des indices]     (colonnes date, indice ; par défaut ipc_alger_2002_2026.csv, à compléter)"""
import csv, hashlib, sys
f = lambda v: f"{0.0 if abs(v) < 0.005 else v:.2f}"; fich = sys.argv[1] if len(sys.argv) > 1 else "ipc_alger_2002_2026.csv"
if hashlib.md5(open("previsions_figees_2027.csv", "rb").read()).hexdigest() != "b5b9cc2e2e9c55b726a6be643367a62a":
    sys.exit("le fichier figé a été modifié")
P = {}
for l in csv.DictReader(open("previsions_figees_2027.csv", encoding="utf-8")):
    P.setdefault(l["mesure"], []).append((l["modele"], *(float(l[q]) for q in ("q100", "q500", "q900"))))
I = {l["date"]: float(l["indice"]) for l in csv.DictReader(open(fich, encoding="utf-8"))}; mois = ["2026-11", "2026-12"] + [f"2027-{m:02d}" for m in range(1, 13)]; S = []
note = lambda y, l, u: (u - l) + 10 * (max(l - y, 0) + max(y - u, 0))
for a, b in zip(["2026-10"] + mois, mois):
    if a in I and b in I:
        y = 100 * (I[b] / I[a] - 1); L = P[f"mois {b[5:]}/{b[:4]}"]; S.append([note(y, q[1], q[3]) for q in L]); m = L[2]
        print(f"{b} : observé {f(y)}, prévu {f(m[2])} [{f(m[1])} ; {f(m[3])}] {'dans les 80 %' if m[1] <= y <= m[3] else 'hors des 80 %'}")
if not S:
    print("aucun mois à juger pour l'instant : la prévision commence en novembre 2026")
else:
    print(f"{len(S)} mois jugés ; score moyen : " + ", ".join(f"{q[0]} {f(sum(s[k] for s in S) / len(S))}" for k, q in enumerate(P["moyenne annuelle 2027"])))
if all(m in I for m in mois):
    a6, a7 = ([I[f"{a}-{m:02d}"] for m in range(1, 13)] for a in (2026, 2027))
    for nom, v in (("moyenne annuelle 2027", 100 * (sum(a7) / sum(a6) - 1)), ("glissement decembre 2027", 100 * (a7[11] / a6[11] - 1))):
        print(f"{nom} : observé {f(v)} ; scores : " + ", ".join(f"{q[0]} {f(note(v, q[1], q[3]))}" for q in P[nom]))
