"""Module 5, séance 5.4 — Des PDF aux phrases qui parlent d'inflation, puis tirage au hasard de 300 phrases (les 100 premières étaient prévues pour un étiquetage humain, non réalisé).

    python preparer_phrases.py DOSSIER_RAPPORTS      (pdftotext nécessaire)
Une phrase commence par une capitale, finit par un point, a 8 à 60 mots, contient un mot commençant par « inflation » (ou désinflation, déflation).
On écarte les débris de tableaux : trop de nombres, pas de verbe courant, texte de deux colonnes mélangées. Doublons écartés. Graine 5401.
"""
import csv, glob, os, random, re, subprocess, sys, unicodedata


def phrases(pdf):
    t = subprocess.run(["pdftotext", "-enc", "UTF-8", pdf, "-"], capture_output=True).stdout.decode("utf-8", "ignore")
    t = unicodedata.normalize("NFKC", t).replace("\u00ad", ""); t = re.sub(r"(?<=[a-zà-ÿ])-\s*\n\s*(?=[a-zà-ÿ])", "", t); t = re.sub(r"\n\s*\n", " ¶ ", t); t = re.sub(r"\s+", " ", t)
    for b in t.split("¶"):
        for p in re.split(r"(?<=[a-zà-ÿ%)»][.;!?]) (?=[A-ZÀ-Ý])|(?<=\d[.;]) (?=[A-ZÀ-Ý][a-zà-ÿ’'])", b):
            yield p.strip()


def bonne(p):
    w = re.findall(r"[A-Za-zÀ-ÿœ]+(?:[’'][A-Za-zÀ-ÿœ]+)?", p); n = re.findall(r"\d+(?:[.,]\d+)?", p)
    return bool(re.search(r"\b(inflation|désinflation|déflation)", p.lower().replace("’", " ").replace("'", " "))) and 8 <= len(w) <= 60 and len(n) <= 0.35 * len(w) and re.match(r"[A-ZÀ-Ý]", p) and p[-1] in ".;" and not re.search(r"Graphique|Tableau|Source|Encadré|https?:|\.{4}", p)


if __name__ == "__main__":
    P, vus = [], set()
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.pdf")), key=lambda f: re.search(r"20\d\d", os.path.basename(f)).group()):
        a = re.search(r"20\d\d", os.path.basename(f)).group()
        for p in phrases(f):
            c = re.sub(r"\W+", "", p.lower())
            if bonne(p) and c not in vus:
                vus.add(c); P.append((a, p))
    print(len(P), "phrases ;", {a: sum(q == a for q, _ in P) for a in sorted({q for q, _ in P})}); random.seed(5401); T = random.sample(range(len(P)), 300)
    with open("phrases_300.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["numero", "annee", "humain", "phrase"]); w.writerows([k + 1, P[i][0], int(k < 100), P[i][1]] for k, i in enumerate(T))
