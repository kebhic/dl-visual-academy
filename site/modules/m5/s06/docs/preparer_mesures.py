"""Module 5, séance 5.6 — Les mesures du texte par rapport annuel, et les fréquences des mots courants.

    python preparer_mesures.py DOSSIER_5.2 DOSSIER_5.4
Écrit : mesures.csv (annee, couverture, fichier, ton, attention) et frequences.csv (mot, puis 23 colonnes : occurrences pour 10 000 mots).
ton : séance 5.4 (part des phrases de hausse moins part des phrases de baisse, en points). attention : séance 5.2 (mots « inflation » pour 1 000 mots).
frequences : mots d'au moins quatre lettres, vus au moins 100 fois en tout, présents dans au moins 20 rapports sur 23.
Les dates de couverture (rapports_dates.csv) ont été lues à la main sur les PDF ; « fichier » : mois de création du PDF, s'il date de l'époque.
"""
import csv, os, sys
import numpy as np

if __name__ == "__main__":
    a, b = map(os.path.abspath, sys.argv[1:3]); ici = os.getcwd(); L = lambda f: list(csv.DictReader(open(f, encoding="utf-8")))
    B = L(os.path.join(a, "blocs_rapports.csv")); AN = [str(k) for k in range(2002, 2025)]; mots = {k: sum(int(l["mots"]) for l in B if l["document"] == k) for k in AN}; att = {k: 1000 * sum(int(l["inflation"]) for l in B if l["document"] == k) / mots[k] for k in AN}
    sys.path.insert(0, b); os.chdir(b); import tp_m5s04 as T; q = np.where(T.NUMERO > 0, T.Y, T.predire(T.modele("ensemble"), np.arange(len(T.P)))); s = (q == "hausse").astype(int) - (q == "baisse").astype(int); os.chdir(ici)
    with open("mesures.csv", "w", newline="", encoding="utf-8") as f:
        e = csv.writer(f, lineterminator="\n"); e.writerow(["annee", "couverture", "fichier", "ton", "attention"])
        for l in L("rapports_dates.csv"): e.writerow([l["annee"], l["couverture"], l["fichier"], f"{100 * s[T.ANNEE == int(l['annee'])].mean():.4f}", f"{att[l['annee']]:.4f}"])
    W = {}
    for l in L(os.path.join(a, "mots_rapports.csv")): W.setdefault(l["mot"], {})[l["annee"]] = int(l["n"])
    G = sorted(w for w, c in W.items() if len(w) >= 4 and sum(c.values()) >= 100 and len(c) >= 20)
    with open("frequences.csv", "w", newline="", encoding="utf-8") as f: e = csv.writer(f, lineterminator="\n"); e.writerow(["mot"] + ["r" + k for k in AN]); e.writerows([w] + [f"{10000 * W[w].get(k, 0) / mots[k]:.4f}" for k in AN] for w in G)
    print(len(G), "mots")
