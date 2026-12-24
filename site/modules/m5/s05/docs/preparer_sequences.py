"""Module 5, séance 5.5 — Des PDF aux suites de mots : les 1 616 phrases de la séance 5.4, avec l'ordre des mots, mais codées.

    python preparer_sequences.py DOSSIER_RAPPORTS DOSSIER_5.4      (pdftotext nécessaire ; DOSSIER_5.4 contient preparer_phrases.py, phrases.csv et tp_m5s04.py)

Écrit : phrases_codees.csv (id, annee, numero, etiquette, maitre, suite). Une suite contient au plus 45 mots, sans majuscules ni ponctuation.
Un mot est gardé s'il est dans au moins 40 phrases, ou dans une liste du dictionnaire de 5.4 et dans au moins 5 phrases. Sinon : « _ ». Nombre : « # ».
Premier jeton : « + », « - » ou « = », le sens des deux pourcentages comparés (règle de 5.4). maitre : réponse de la règle « chiffres, puis dictionnaire ».
"""
import collections, csv, glob, os, re, sys

if __name__ == "__main__":
    sys.path.insert(0, sys.argv[2])
    from preparer_phrases import bonne, phrases
    P, vus = [], set()
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.pdf")), key=lambda f: re.search(r"20\d\d", os.path.basename(f)).group()):
        for p in phrases(f):
            c = re.sub(r"\W+", "", p.lower())
            if bonne(p) and c not in vus:
                vus.add(c); P.append(re.findall(r"\d+(?:[.,]\d+)?|[a-zà-öø-ÿœ]{2,}", p.lower()))
    D = list(csv.DictReader(open(os.path.join(sys.argv[2], "phrases.csv"), encoding="utf-8"))); assert len(D) == len(P)
    tp = open(os.path.join(sys.argv[2], "tp_m5s04.py"), encoding="utf-8").read(); H, B = (set(re.search(n + r' = set\("""(.*?)"""', tp, re.S).group(1).split()) for n in ("MONTE", "BAISSE"))
    S = [["#" if w[0].isdigit() else w for w in p[:45]] for p in P]; n = collections.Counter(w for s in S for w in set(s)); garde = {w for w in n if n[w] >= 40 or (w in H | B and n[w] >= 5)}
    with open("phrases_codees.csv", "w", newline="", encoding="utf-8") as g:
        e = csv.writer(g, lineterminator="\n"); e.writerow(["id", "annee", "numero", "etiquette", "maitre", "suite"])
        for d, p, s in zip(D, P, S):
            k = len(set(p) & H) - len(set(p) & B); c = int(d["chiffres"]); m = "hausse" if c > 0 or (c == 0 and k > 0) else "baisse" if c < 0 or k < 0 else "autre"
            e.writerow([d["id"], d["annee"], d["numero"], d["etiquette"], m, " ".join(["=+-"[c]] + [w if w in garde else "_" for w in s])])
    print(len(P), "phrases ;", len(garde), "mots gardés")
