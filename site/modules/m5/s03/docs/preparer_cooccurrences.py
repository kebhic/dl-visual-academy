"""Module 5, séance 5.3 — Des PDF aux cooccurrences : qui est voisin de qui, à cinq mots près ?

    python preparer_cooccurrences.py DOSSIER_RAPPORTS      (pdftotext, du paquet poppler, est nécessaire)

Même nettoyage qu'en 5.1. On garde les mots d'au moins quatre lettres, vus au moins 100 fois, hors d'une liste de mots vides écrite ci-dessous.
Deux mots gardés sont voisins s'ils sont à cinq positions ou moins dans le texte ; les mots non gardés occupent leur position.
Écrit : vocabulaire.csv (mot, n) et cooccurrences.csv (mot1, mot2, n), avec mot1 avant mot2.
"""
import collections, csv, glob, os, re, subprocess, sys, unicodedata
FENETRE, SEUIL = 5, 100
VIDES = set("""
afin ainsi algérie alors annuel année années août après au-delà aussi autant autre autres avait avant avec avoir avril ayant banque bien celle celles
celui cependant certaines certains cette ceux chapitre chaque chez cinq comme contre cours dans depuis deux dinars doit doivent dollars donc dont
durant décembre effet elle elles encore entre fait fois février graphique grâce huit janvier juillet juin jusqu leur leurs lors mais mars milliards
millions moins même mêmes neuf notamment novembre octobre page part pendant peut peuvent plus plusieurs pour premier première puis quant quatre
quelque quelques rapport respectivement sans second seconde selon sept septembre sera serait seront soit sont sous suit suite suivant tableau tandis
titre tous tout toute toutefois toutes trois très vers également étaient était étant être
""".split())


def mots(pdf):
    t = subprocess.run(["pdftotext", "-enc", "UTF-8", pdf, "-"], capture_output=True).stdout.decode("utf-8", "ignore")
    t = unicodedata.normalize("NFKC", t).replace("\u00ad", ""); t = re.sub(r"(?<=[a-zà-ÿ])-\s*\n\s*(?=[a-zà-ÿ])", "", t).lower()
    return re.findall(r"[a-zà-öø-ÿœ]{2,}", t)


if __name__ == "__main__":
    D = [mots(p) for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.pdf")))]; C = collections.Counter(w for m in D for w in m); X = collections.Counter()
    V = sorted(w for w in C if C[w] >= SEUIL and len(w) >= 4 and w not in VIDES); S = set(V)
    for m in D:
        for i, a in enumerate(m):
            if a in S:
                X.update((min(a, b), max(a, b)) for b in m[i + 1:i + FENETRE + 1] if b in S and b != a)
    for nom, L in (("vocabulaire.csv", [["mot", "n"]] + [[w, C[w]] for w in V]), ("cooccurrences.csv", [["mot1", "mot2", "n"]] + [[a, b, n] for (a, b), n in sorted(X.items())])):
        with open(nom, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows(L)
    print(len(V), "mots,", len(X), "paires,", 2 * sum(X.values()), "voisinages")
