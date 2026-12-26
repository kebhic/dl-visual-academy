# -*- coding: utf-8 -*-
"""construire_videotheque.py -- fabrique /videotheque/ (français) et /videotheque/en/ (anglais).

    python construire_videotheque.py

Lit contenu.py (textes), chapitres.json (chapitres et transcriptions) et ../catalogue.json (titres des séances).
N'écrit que dans site/videotheque, site/assets/videotheque.* : le reste du site n'est jamais touché.
Les vidéos découpées sont dans site/media/v<numéro>/ (l-fr, l-en : longues ; s-fr, s-en : courtes).
Pour passer une vidéo sur YouTube : ajouter yt={"l-fr": "identifiant", ...} au sujet dans contenu.py. Pandoc est nécessaire.
"""
import html, json, re, shutil, subprocess
from functools import lru_cache
from pathlib import Path
from contenu import SALLES, ETAPES, S
ICI = Path(__file__).resolve().parent; SITE = ICI.parent.parent / "site"; SORTIE = SITE / "videotheque"
CAT = json.loads((ICI.parent / "catalogue.json").read_text(encoding="utf-8")); LG = ("fr", "en"); CH = json.loads((ICI / "chapitres.json").read_text(encoding="utf-8"))
def h(t): return re.sub(r"(?<=\d) (?=\d{3}\b)", "\u00a0", re.sub(r" ([?!:;»$%])", "\u00a0\\1", html.escape(t))).replace("« ", "«\u00a0")
T = {k: v for k, v in dict(
 nom=("Vidéothèque", "Video library"), site=("Deep Learning Visual Academy",)*2, parcours=("Parcours", "Course (in French)"), apropos=("À propos", "About (in French)"),
 contenu=("Aller au contenu", "Skip to content"), nav=("Navigation principale", "Main navigation"), titre=("Une idée difficile, sept minutes, et tout s'éclaire", "One hard idea, seven minutes, and it all makes sense"),
 intro=("Chaque sujet part d'une question simple, passe par un calcul à la main et une preuve, puis se confronte à de vraies données. Il existe en deux films : un long pour comprendre, un court d'une minute pour découvrir.", "Each topic starts from a simple question, goes through a hand calculation and a proof, then faces real data. It comes as two films: a long one to understand, and a one-minute one to discover."),
 cherche=("Chercher un sujet", "Search for a topic"), exemple=("Nash, Bayes, pétrole…", "Nash, Bayes, oil…"), un=("sujet trouvé", "topic found"), mot=("sujets trouvés", "topics found"), rien=("Aucun sujet ne correspond. Essayez un mot plus court.", "No topic matches. Try a shorter word."),
 attente=("Films terminés, mise en ligne en préparation.", "Films completed, going online soon."), salles=("Les salles", "The rooms"),
 chapitres=("Chapitres", "Chapters"), reponse=("La réponse courte", "The short answer"), formules=("Ce que dit la formule", "What the formula says"), main=("À la main", "By hand"), cas=("Sur de vraies données", "On real data"), limites=("À garder en tête", "Keep in mind"),
 aussi=("Pour approfondir dans le cours", "Going deeper in the course (in French)"), court=("En une minute", "In one minute"), courtt=("La même idée, en version courte, à partager sur un téléphone.", "The same idea, in a short version to share on a phone."), texte=("Le texte du film, chapitre par chapitre", "The film's text, chapter by chapter"),
 prec=("Sujet précédent", "Previous topic"), suiv=("Sujet suivant", "Next topic"), lire=("Lancer la vidéo", "Play the video"), err=("Cette vidéo ne se charge pas. Vérifiez votre connexion, puis rechargez la page.", "This video does not load. Check your connection, then reload the page."),
 bientot=("Version longue bientôt sur YouTube", "Full version coming soon on YouTube"), enatt=("En attendant, regardez la version d'une minute.", "Meanwhile, watch the one-minute version."), uneminute=("1 minute", "1 minute"),
 autre=("English", "Français"), univ=("Université Abderrahmane Mira de Béjaïa — FSECSG", "University of Béjaïa, Algeria — FSECSG"), js=("Activez JavaScript pour lire la vidéo.", "Enable JavaScript to play the video.")).items()}
PARCOURS = {k: [x for _, l in v for x in l] for k, v in ETAPES.items()}; SALLE = {n: k for k, v in PARCOURS.items() for n in v}
def a_voir(l, n, sorte="l"): k = f"{sorte}-{LG[l]}"; return bool(S[n].get("yt", {}).get(k)) or (SITE / f"media/v{n}/{k}/index.m3u8").exists()


@lru_cache(None)
def insecables(t):
    """Espaces insécables hors des formules : milliers, unités, ponctuation double."""
    q = re.split(r"(\$\$.*?\$\$|\$[^$]*\$)", t, flags=re.S)
    for i in range(0, len(q), 2):
        q[i] = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "\u00a0", q[i]); q[i] = re.sub(r"(?<=\d) (?=(?:km|mm|m|cm|euros|dollars|ans|h|min)\b)", "\u00a0", q[i]); q[i] = re.sub(r" ([?!:;»%])", "\u00a0\\1", q[i]).replace("« ", "«\u00a0")
    return "".join(q)
def uni(t):
    """Trait d'union insécable devant un pronom : « peut-elle » ne se coupe pas."""
    return re.sub(r"(?<=\w)-(?=(?:t-)?(?:ils?|elles?|on|nous|vous|ce)\b)", "\u2011", t)
def md(t):
    t = insecables(t)
    r = subprocess.run(["pandoc", "-f", "markdown-smart", "-t", "html", "--mathml", "--wrap=none"], input=t.encode(), capture_output=True, check=True).stdout.decode().strip()
    r = re.sub(r"<annotation.*?</annotation>", "", r, flags=re.S)
    r = re.sub(r"<mn>(\d+)</mn><mo[^>]*>,</mo><mn>(\d+)</mn>", r"<mn>\1,\2</mn>", r)     # virgule décimale française
    r = re.sub(r"<mn>(\d+)</mn><mo[^>]*>,</mo><msup><mn>(\d+)</mn>", r"<msup><mn>\1,\2</mn>", r)
    return re.sub(r"(<math(?:(?!</math>).)*</math>)([.,])", r'<span class="nw">\1\2</span>', r, flags=re.S)


def ligne(t): return re.sub(r"^<p>(.*)</p>$", r"\1", md(t), flags=re.S)
def temps(s): s = int(s); return f"{s//60}:{s % 60:02d}"
def adresse(l, n=None): return ("" if l == 0 else "en/") + (S[n]["slug"][l] + "/" if n else "")


def page(l, titre, desc, corps, chemin, autre):
    """chemin, autre : adresses relatives à /videotheque/ de cette page et de sa traduction."""
    v = "../" * chemin.count("/"); r = v + "../"; t = lambda k: T[k][l]
    ici, la = (("FR", "EN") if l == 0 else ("EN", "FR"))
    choix = f'<span lang="{"fr" if l == 0 else "en"}">{ici}</span>', f'<a href="{v or "./"}{autre}" lang="{"en" if l == 0 else "fr"}" hreflang="{"en" if l == 0 else "fr"}" aria-label="{t("autre")}">{la}</a>'
    return f"""<!DOCTYPE html>
<html lang="{'fr' if l == 0 else 'en'}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{h(titre)}</title>
<meta name="description" content="{h(desc)}">
<meta name="theme-color" content="#0A0F24">
<link rel="alternate" hreflang="{'en' if l == 0 else 'fr'}" href="{v or './'}{autre}">
<link rel="icon" href="{r}assets/icone.svg" type="image/svg+xml">
<link rel="stylesheet" href="{r}assets/style.css">
<link rel="stylesheet" href="{r}assets/videotheque.css">
</head>
<body class="vt">
<a class="evitement" href="#contenu">{t('contenu')}</a>
<header class="entete">
  <a class="marque" href="{r}"><img src="{r}assets/icone.svg" alt="" width="34" height="34"><span>{t('site')}</span></a>
  <nav aria-label="{t('nav')}">
    <a href="{v or './'}{adresse(l)}" aria-current="true">{t('nom')}</a>
    <a href="{r}#parcours">{t('parcours')}</a>
    <a href="{r}a-propos/">{t('apropos')}</a>
    <span class="langue">{''.join(choix if l == 0 else choix[::-1])}</span>
  </nav>
</header>
<main id="contenu">
{corps}
</main>
<footer class="pied">
  <p><strong>{h(CAT['auteur'])}</strong> · {t('univ')}</p>
  <p><a href="{h(CAT['youtube'])}" rel="noopener">▶ {h(CAT['signature'])}</a></p>
</footer>
<script src="{r}assets/hls.light.min.js" defer></script>
<script src="{r}assets/videotheque.js" defer></script>
</body>
</html>
"""


def ecran(l, n, sorte, titre, r):
    cle = f"{sorte}-{'fr' if l == 0 else 'en'}"; m = f"{r}media/v{n}/{cle}/"; yt = S[n].get("yt", {}).get(cle)
    cl = "vt-ecran" + (" haut" if sorte == "s" else "")
    if not a_voir(l, n, sorte):
        return f'<div class="{cl} vt-bientot"><img src="{m}affiche.jpg" alt=""><p><strong>{T["bientot"][l]}</strong><br><a href="#court">{T["enatt"][l]}</a></p></div>'
    if yt:
        b = f"https://www.youtube-nocookie.com/embed/{yt}"
        return f'<div class="{cl}"><iframe src="{b}" data-base="{b}" title="{h(titre)}" allow="autoplay; encrypted-media; picture-in-picture; fullscreen" loading="lazy"></iframe></div>'
    return (f'<div class="{cl}"><video playsinline preload="none" poster="{m}affiche.jpg" data-hls="{m}index.m3u8" aria-label="{h(titre)}"></video>'
            f'<button class="vt-lancer" type="button" aria-label="{T["lire"][l]}"><span></span></button></div><noscript><p>{T["js"][l]}</p></noscript><p class="vt-erreur" hidden>{T["err"][l]}</p>')


def lien_cours(c):
    p = c.split("/")
    if p[0] == "seances": return f"Module 1, {CAT['seances'][str(int(p[1][1:]))]['titre']}"
    if p[0] == "episodes": return f"Épisode {p[1][1:]}, {CAT['episodes'][p[1][1:]]}"
    m = next(x for x in CAT["modules"] if x["id"] == p[1]); return f"Module {m['numero']}, {m['seances'][str(int(p[2][1:]))]['titre']}"


def sujet(l, n):
    s, c = S[n], CH[n]; t = lambda k: T[k][l]; titre = s["t"][l]; suite = PARCOURS[SALLE[n]]; k = suite.index(n); pret = a_voir(l, n); L = "fr" if l == 0 else "en"
    chemin = adresse(l, n); v = "../" * chemin.count("/"); r = v + "../"; acc = v + adresse(l); salle = next(x for x in SALLES if x[0] == SALLE[n])
    chap = "".join((f'<li><button type="button" data-t="{x["t"]}">' if pret else '<li><div>') + f'<time>{temps(x["t"])}</time><span>{h(x[L] or "Introduction")}</span>' + ('</button></li>' if pret else '</div></li>') for x in c["ch"])
    formules = "".join(f'<figure class="vt-formule"><div class="f">{md("$$" + (f if l == 0 else anglais(f)) + "$$")}</div><figcaption>{md(e[l])}</figcaption></figure>' for f, e in s["f"])
    cours = "".join(f'<li><a href="{r}{x}/">{h(lien_cours(x))}</a></li>' for x in s.get("s", ()))
    texte = "".join(f'<h3>{temps(x["t"])} · {h(x[L] or "Introduction")}</h3>' + "".join(f"<p>{h(b[1 + l])}</p>" for b in x["b"]) for x in c["ch"])
    vois = lambda j, cl, mot: f'<a class="{cl}" href="{v}{adresse(l, suite[j])}"><small>{mot}</small><br>{h(S[suite[j]]["t"][l])}</a>' if 0 <= j < len(suite) else ""
    corps = f"""<article class="vt-sujet s-{salle[0]}">
<nav class="ariane" aria-label="{'Fil d’Ariane' if l == 0 else 'Breadcrumb'}"><a href="{acc}">{t('nom')}</a> › <a href="{acc}#{salle[0]}">{h(salle[1][l])}</a></nav>
<h1>{h(titre)}</h1>
<p class="vt-question">{uni(h(s['q'][l]))}</p>
<div class="vt-scene">
<div>{ecran(l, n, 'l', titre, r)}</div>
<nav class="vt-chapitres" aria-label="{t('chapitres')}"><h2>{t('chapitres')}</h2><ol>{chap}</ol></nav>
</div>
<div class="vt-corps">
<div>
<section><h2>{t('reponse')}</h2><p class="vt-reponse">{ligne(s['r'][l])}</p></section>
<section><h2>{t('formules')}</h2>{formules}</section>
<section><h2>{t('main')}</h2><ol class="vt-main">{''.join('<li>' + md(x) + '</li>' for x in s['m'][l])}</ol></section>
<section><h2>{t('cas')}</h2><p>{ligne(s['c'][l])}</p></section>
<section><h2>{t('limites')}</h2><p>{ligne(s['l'][l])}</p></section>
{f'<section><h2>{t("aussi")}</h2><ul class="vt-aussi" lang="fr">{cours}</ul></section>' if cours else ''}
<details class="bloc"><summary>{t('texte')}</summary><div class="vt-texte">{texte}</div></details>
</div>
<aside class="vt-court" id="court"><h2>{t('court')}</h2>{ecran(l, n, 's', titre + ' (' + t('court').lower() + ')', r)}<p>{t('courtt')}</p></aside>
</div>
<nav class="suite">{vois(k - 1, 'prec', t('prec'))}{vois(k + 1, 'suiv', t('suiv'))}</nav>
</article>"""
    d = SORTIE / chemin; d.mkdir(parents=True, exist_ok=True)
    (d / "index.html").write_text(page(l, f"{titre} · {t('nom')}", s["q"][l], corps, chemin, adresse(1 - l, n)), encoding="utf-8")


def anglais(f):
    for a, b in (("durée moyenne", "average duration"), ("tous différents", "all different"), ("changer gagne", "switching wins"), ("63{,}7", "63.7"), ("36{,}8", "36.8"), ("0{,}618", "0.618"), ("0{,}85", "0.85"), ("0{,}15", "0.15"), ("au moins une fausse alarme", "at least one false alarm"), ("aucun effet", "no effect"), ("SC_{", "SS_{"), ("{entre}", "{between}"), ("{dans}", "{within}"), ("1{,}96", "1.96"), ("0{,}84", "0.84"), ("0{,}368", "0.368"), ("arrivée", "arrival"), ("départ", "start"), ("forêt", "forest"), ("totale", "total"), ("intra", "within"), ("inter", "between"), ("biais", "bias"), ("écart-type", "std. dev."), ("moyenne", "mean"), ("1{,}18", "1.18"), ("0{,}5", "0.5"), ("aire du creux", "area of the sag"), ("bonne", "good"), ("mauvaise", "bad"), ("demandes", "requests"), ("rang moyen", "average rank"), ("contre", "versus"), ("pente maximale", "maximum slope"), ("MCO", "OLS"), (" part}", " leaves}"), ("présents", "present"), ("récession", "recession")): f = f.replace(a, b)
    return f


def accueil(l):
    t = lambda k: T[k][l]; chemin = adresse(l); v = "../" * chemin.count("/"); r = v + "../"; L = "fr" if l == 0 else "en"; b = []
    nb = sum(len(x[3]) for x in SALLES if x[3]) + len(S); ouvertes = sorted(SALLES, key=lambda x: (x[3] is not None, not (x[3] is None and all(a_voir(l, n) for n in PARCOURS[x[0]]))))   # d'abord les salles complètes
    for ident, nom, res, liste in ouvertes:
        x = f'<section class="vt-salle s-{ident}" id="{ident}"><h2>{h(nom[l])}</h2><p class="chapo">{h(res[l])}{"" if liste is None else " " + t("attente")}</p>'
        if liste is None:
            for i, (e, l_) in enumerate(ETAPES[ident]):
                x += f'<div class="vt-etape"><h3><b>{i + 1}</b>{h(e[l])}</h3><ul class="vt-films">' + "".join(
                    f'<li data-cle="{h(" ".join((n, S[n]["t"][0], S[n]["t"][1], S[n]["q"][l], S[n]["r"][l], S[n]["c"][l], S[n]["l"][l])))}"><a href="{v}{adresse(l, n)}"><span class="cadre"><img src="{r}media/v{n}/l-{L}/carte.jpg" alt="" loading="{"eager" if i == 0 and ident == ouvertes[0][0] else "lazy"}" width="640" height="283"><span class="duree">{temps(CH[n]["dur"]) if a_voir(l, n) else t("uneminute")}</span></span><span class="t">{h(S[n]["t"][l])}</span><span class="q">{uni(h(S[n]["q"][l]))}</span></a></li>' for n in l_) + "</ul></div>"
        else:
            x += '<ul class="vt-attente">' + "".join(f'<li data-cle="{h(" ".join(s))}">{h(s[1 + l])}</li>' for s in liste) + "</ul>"
        b.append(x + "</section>")
    corps = f"""<section class="vt-une"><h1>{h(t('titre'))}</h1><p>{h(t('intro'))}</p>
<div class="vt-outil"><input id="vt-chercher" type="search" placeholder="{h(t('exemple'))}" aria-label="{t('cherche')}"><output id="vt-bilan" for="vt-chercher" data-un="{t('un')}" data-mot="{t('mot')}">{(f'{len(S)} sujets à regarder' if l == 0 else f'{len(S)} topics to watch') + ('' if nb == len(S) else (f', {nb - len(S)} en préparation' if l == 0 else f', {nb - len(S)} on the way'))}</output></div></section>
<nav aria-label="{t('salles')}"><ul class="vt-salles">{''.join(f'<li class="s-{x[0]}"><a href="#{x[0]}">{h(x[1][l])}</a></li>' for x in ouvertes)}</ul></nav>
{''.join(b)}
<p class="vt-rien" hidden>{t('rien')}</p>"""
    d = SORTIE / chemin; d.mkdir(parents=True, exist_ok=True)
    (d / "index.html").write_text(page(l, f"{t('nom')} · {t('site')}", t("intro"), corps, chemin, adresse(1 - l) or "./"), encoding="utf-8")


if __name__ == "__main__":
    for l in (0, 1): _sl = [v['slug'][l] for v in S.values()]; assert len(set(_sl)) == len(_sl), 'même adresse pour deux sujets : '+str({x for x in _sl if _sl.count(x) > 1})
    if SORTIE.exists(): shutil.rmtree(SORTIE)
    for f in ("videotheque.css", "videotheque.js"): shutil.copy2(ICI / f, SITE / "assets" / f)
    for l in (0, 1):
        accueil(l)
        for n in SALLE: sujet(l, n)
    print(len(list(SORTIE.rglob("*.html"))), "pages")
