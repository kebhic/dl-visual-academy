"""Module 5, séance 5.4 — Des PDF aux traits : toutes les phrases qui parlent d'inflation, leurs mots, et la comparaison de deux pourcentages.

    python preparer_traits.py DOSSIER_RAPPORTS      (pdftotext nécessaire ; preparer_phrases.py et etiquettes_ia.csv dans le même dossier)

Écrit : phrases.csv (id, annee, numero et etiquette si la phrase est parmi les 300, chiffres) et mots_phrases.csv (id, mot).
chiffres : +1 si « X % ... contre Y % » avec X > Y, ou « de X % à Y % » avec Y > X ; -1 dans le cas contraire ; 0 sinon (première comparaison trouvée).
"""
import csv, glob, os, random, re, sys
from preparer_phrases import bonne, phrases
N = r"(-?\s?\d+(?:[.,]\d+)?)\s?%"


def chiffres(p):
    v = lambda s: float(s.replace(" ", "").replace(",", ".")); L = []
    for m in re.finditer(N + r"[^%]{0,60}?\bcontre\b[^%]{0,40}?" + N, p):
        L.append((m.start(), v(m[1]) - v(m[2])))
    for m in re.finditer(r"\bde " + N + r"[^%]{0,40}?\bà\b[^%]{0,15}?" + N, p):
        L.append((m.start(), v(m[2]) - v(m[1])))
    d = min(L)[1] if L else 0; return (d > 0) - (d < 0)


if __name__ == "__main__":
    P, vus = [], set()
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.pdf")), key=lambda f: re.search(r"20\d\d", os.path.basename(f)).group()):
        for p in phrases(f):
            c = re.sub(r"\W+", "", p.lower())
            if bonne(p) and c not in vus:
                vus.add(c); P.append((re.search(r"20\d\d", os.path.basename(f)).group(), p))
    random.seed(5401); T = {i: k + 1 for k, i in enumerate(random.sample(range(len(P)), 300))}; E = {l["numero"]: l["etiquette"] for l in csv.DictReader(open("etiquettes_ia.csv"))}
    with open("phrases.csv", "w", newline="", encoding="utf-8") as f, open("mots_phrases.csv", "w", newline="", encoding="utf-8") as g:
        a, b = csv.writer(f, lineterminator="\n"), csv.writer(g, lineterminator="\n"); a.writerow(["id", "annee", "numero", "etiquette", "chiffres"]); b.writerow(["id", "mot"])
        for i, (an, p) in enumerate(P):
            n = T.get(i, 0); a.writerow([i + 1, an, n, E.get(str(n), ""), chiffres(p)]); b.writerows([i + 1, w] for w in sorted(set(re.findall(r"[a-zà-öø-ÿœ]{2,}", p.lower()))))
