# -*- coding: utf-8 -*-
"""encadres.py -- encadré « À voir en vidéo » des séances et des épisodes, d'après les liens s=[...] de contenu.py.

    python encadres.py      remet l'encadré à jour dans les pages déjà construites de site/

../construire.py appelle encadre() quand il fabrique une page : les encadrés restent après chaque mise à jour du cours.
"""
import html, re
from pathlib import Path
try:
    from contenu import S, ETAPES
except ImportError:
    from .contenu import S, ETAPES

SITE = Path(__file__).resolve().parents[2] / "site"
DEBUT, FIN = "<!-- encadre-video -->", "<!-- /encadre-video -->"
ORDRE = [n for etapes in ETAPES.values() for _, liste in etapes for n in liste]
nb = lambda t: re.sub(r"(?<=\d) (?=\d{3})", "\u202f", re.sub(r" ([?!:;»%$])", "\u00a0\\1", t)).replace("« ", "«\u00a0")


def encadre(page, r):
    """page : adresse dans le site, par exemple « modules/m0/s04 » ; r : chemin vers la racine, « ../../../ »."""
    films = [n for n in ORDRE if page in S[n].get("s", ())]
    if not films:
        return ""
    v = ""
    for n in films:
        s = S[n]
        longue = (SITE / f"media/v{n}/l-fr/index.m3u8").exists() or (s.get("yt") or {}).get("l-fr")
        v += (f"<li><a href='{r}videotheque/{s['slug'][0]}/'><img src='{r}media/v{n}/l-fr/carte.jpg' alt='' loading='lazy' width='640' height='283'>"
              f"<span class='t'>{html.escape(nb(s['t'][0]))}</span><span class='q'>{html.escape(nb(s['q'][0]))}</span>"
              f"<span class='m'>{'Film complet et version d’une minute' if longue else 'Version d’une minute'}</span></a></li>")
    return f"{DEBUT}<section class='bloc a-voir'><h2>À voir en vidéo</h2><p class='chapo'>{'Une idée de cette séance, expliquée' if len(films) == 1 else 'Des idées de cette séance, expliquées'} en peu de temps.</p><ul class='vignettes'>{v}</ul></section>{FIN}"


def main():
    n = 0
    for f in sorted([*SITE.glob("modules/*/s*/index.html"), *SITE.glob("seances/s*/index.html"), *SITE.glob("episodes/e*/index.html")]):
        page = f.parent.relative_to(SITE).as_posix()
        avant = f.read_text(encoding="utf-8")
        t = re.sub(re.escape(DEBUT) + ".*?" + re.escape(FIN) + r"\n?", "", avant, flags=re.S)
        e = encadre(page, "../" * (page.count("/") + 1))
        if e:
            repere = "<details class='bloc'><summary>Transcription minutée</summary>"
            repere = repere if repere in t else "</article>"
            t = t.replace(repere, e + "\n" + repere, 1); n += 1
        if t != avant:
            f.write_text(t, encoding="utf-8")
    prevues = {x for s in S.values() for x in s.get("s", ())}
    absentes = [x for x in sorted(prevues) if not (SITE / x / "index.html").exists()]
    print(n, "pages avec encadré", "; pages introuvables : " + ", ".join(absentes) if absentes else "")


if __name__ == "__main__":
    main()
