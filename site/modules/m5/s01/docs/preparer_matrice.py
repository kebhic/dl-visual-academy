"""Module 5, séance 5.1 — Des PDF à la matrice complète, à l'effet de chaque règle et à la croissance du vocabulaire.

    python preparer_matrice.py DOSSIER_RAPPORTS      (pdftotext, du paquet poppler, est nécessaire)

Écrit : matrice_rapports.csv (mot, annee, n : toutes les cases non nulles) ; effets_regles.csv ; croissance.csv (vocabulaire tous les 10 000 mots).
"""
import collections, csv, glob, os, re, subprocess, sys, unicodedata


def nettoyer(t, ligatures=True, cesures=True, minuscules=True):
    t = t.replace("\u00ad", ""); t = unicodedata.normalize("NFKC", t) if ligatures else t
    t = re.sub(r"(?<=[a-zà-ÿ])-\s*\n\s*(?=[a-zà-ÿ])", "", t) if cesures else t
    return t.lower() if minuscules else t


def mots(t, motif=r"[a-zà-öø-ÿœ]{2,}"):
    return re.findall(motif, t)


def ecrire(nom, L):
    with open(nom, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(L)


if __name__ == "__main__":
    T = {}
    for p in glob.glob(os.path.join(sys.argv[1], "*.pdf")):
        T[int(re.search(r"20\d\d", os.path.basename(p)).group())] = subprocess.run(["pdftotext", "-enc", "UTF-8", p, "-"], capture_output=True).stdout.decode("utf-8", "ignore")
    M = {a: mots(nettoyer(T[a])) for a in sorted(T)}; C = {a: collections.Counter(m) for a, m in M.items()}; tot = sum(C.values(), collections.Counter())
    ecrire("matrice_rapports.csv", [["mot", "annee", "n"]] + [[w, a, C[a][w]] for w in sorted(tot) for a in M if C[a][w]])
    R = [["regle", "mots", "vocabulaire", "inflation"]]
    for nom, k, motif in (("toutes les règles", {}, None), ("sans recoller les césures", {"cesures": False}, None), ("sans remplacer les ligatures", {"ligatures": False}, None), ("sans passer en minuscules", {"minuscules": False}, r"[A-Za-zÀ-ÖØ-öø-ÿŒœ]{2,}"), ("sans les lettres accentuées", {}, r"[a-z]{2,}")):
        c = collections.Counter(); [c.update(mots(nettoyer(t, **k), *([motif] if motif else []))) for t in T.values()]; R.append([nom, sum(c.values()), len(c), sum(n for w, n in c.items() if w.startswith("inflation"))])
    ecrire("effets_regles.csv", R); vus, G, n = set(), [["mots_lus", "vocabulaire"]], 0
    for a in M:
        for w in M[a]:
            vus.add(w); n += 1
            if n % 10000 == 0:
                G.append([n, len(vus)])
    ecrire("croissance.csv", G + [[n, len(vus)]]); print(R, n, len(vus))
