"""Module 5 — Du PDF aux tableaux : prépare les fichiers de comptage à partir des publications de la Banque d'Algérie.

    python preparer_corpus.py DOSSIER_RAPPORTS DOSSIER_NOTES      (dossiers des PDF ; pdftotext, du paquet poppler, est nécessaire)

Écrit : mots_rapports.csv (mot, annee, n) ; blocs_rapports.csv et blocs_notes.csv (comptages par bloc de 500 mots).
Règles : fins de ligne et césures recollées, minuscules, apostrophes et tirets séparent, suites d'au moins deux lettres.
"""
import collections, csv, glob, os, re, subprocess, sys, unicodedata
THEMES = {"inflation": r"inflation\w*", "petrole": r"hydrocarbures?|pétrole|pétrolier\w*|pétrolière\w*|brent|gaz", "change": r"change|dinars?|dévaluation|dépréciation", "credit": r"crédits?", "reserves": r"réserves?"}


def mots(pdf):
    t = subprocess.run(["pdftotext", "-enc", "UTF-8", pdf, "-"], capture_output=True).stdout.decode("utf-8", "ignore")
    t = unicodedata.normalize("NFKC", t).replace("\u00ad", ""); t = re.sub(r"(?<=[a-zà-ÿ])-\s*\n\s*(?=[a-zà-ÿ])", "", t).lower()
    return re.findall(r"[a-zà-öø-ÿœ]{2,}", t)


def blocs(nom, m, taille=500):
    for b in range(max(1, round(len(m) / taille))):
        i, j = b * taille, len(m) if b == max(1, round(len(m) / taille)) - 1 else (b + 1) * taille; x = m[i:j]
        yield [nom, b + 1, len(x)] + [sum(bool(re.fullmatch(r, w)) for w in x) for r in THEMES.values()]


def periode(nom):                                            # date de fin de la période couverte par une note, en mois (AAAA-MM)
    n = unicodedata.normalize("NFKD", nom.lower()); a = re.search(r"20\d\d", n).group()
    for r, m in ((r"1er-?_?trimestre|1e-trimestre", "03"), (r"3e-?trimestre|9-premiers|neuf-premiers", "09"), (r"4e-trimestre|2e(me)?-semestre", "12"), (r"1er?-?semestre|premiersemestre", "06")):
        if re.search(r, n):
            return f"{a}-{m}"
    raise ValueError(nom)


if __name__ == "__main__":
    R, L = {}, []
    for p in glob.glob(os.path.join(sys.argv[1], "*.pdf")):
        R[int(re.search(r"20\d\d", os.path.basename(p)).group())] = mots(p)
    N = {}
    for p in glob.glob(os.path.join(sys.argv[2], "*.pdf")):
        N.setdefault(periode(os.path.basename(p)), []).append((p, mots(p)))
    c = {a: collections.Counter(m) for a, m in R.items()}; tot = sum(c.values(), collections.Counter())
    with open("mots_rapports.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["mot", "annee", "n"])
        w.writerows([m, a, c[a][m]] for m in sorted(tot) if tot[m] >= 20 for a in sorted(c) if c[a][m])
    for fich, S in (("blocs_rapports.csv", [(a, R[a]) for a in sorted(R)]), ("blocs_notes.csv", [(d, m) for d in sorted(N) for _, m in N[d]])):
        with open(fich, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(["document", "bloc", "mots", *THEMES])
            for nom, m in S:
                w.writerows(blocs(nom, m))
    print({d: [os.path.basename(p) for p, _ in v] for d, v in sorted(N.items())}); print({a: len(m) for a, m in sorted(R.items())})
