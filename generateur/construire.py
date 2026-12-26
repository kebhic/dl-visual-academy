# -*- coding: utf-8 -*-
"""construire.py -- fabrique le site « Deep Learning Visual Academy » pour Cloudflare Workers.

Usage (PowerShell, depuis ce dossier) :
    python construire.py --source "D:\\mlp_film"
    python construire.py --source "D:\\mlp_film" --source "D:\\Telechargements\\MLP"

Le script cherche, dans tous les sous-dossiers des --source :
  - les films de la série     MLP_Visual_Academy_E05_<nom>.mp4  (et ..._sans_sous_titres.mp4)
  - leurs sous-titres         MLP_Visual_Academy_E05_<nom>.srt
  - leur narration            MLP_Visual_Academy_E05_<nom>_narration.md
  - leur dossier              E05_dossier_pedagogique.md
  - les vidéos des séances    MLP_V2_S04_<nom>.mp4
  - les documents             seance04_cours.pdf, _exercices, _tp, _synthese, _projet
  - les programmes            fichiers .R, .py, .csv rangés directement dans un dossier seance04
  - les archives              MLP_V2_S04_documents.zip

Ces noms sont ceux du module 1 (le perceptron multicouche). Les autres modules du parcours
(déclarés dans catalogue.json, rubrique « modules ») suivent une seule règle de nommage :
  - tout fichier dont le nom commence par DLVA_M0_S01_ appartient à la séance 1 du module 0 :
    DLVA_M0_S01_<nom>.mp4 (et ..._sans_sous_titres.mp4), .srt, _narration.md,
    DLVA_M0_S01_cours.pdf (_exercices, _tp, _synthese, _projet), DLVA_M0_S01_documents.zip ;
  - les fichiers .R, .py, .csv rangés directement dans un dossier nommé DLVA_M0_S01.

Chaque vidéo est découpée en segments HLS de quelques mégaoctets (Cloudflare refuse
les fichiers de plus de 25 Mio), sans réencodage quand c'est possible. Le site est écrit
dans le dossier « site ». Un fichier déjà découpé n'est pas refait s'il n'a pas changé.

Seuls Python 3.9+ et ffmpeg/ffprobe sont nécessaires. Pandoc (ou Quarto) sert, s'il est
présent, à convertir les dossiers pédagogiques en HTML.
"""
import argparse
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
LIMITE_FICHIER = 25 * 1024 * 1024        # Cloudflare Workers : 25 Mio par fichier
LIMITE_NB = 20000                        # Cloudflare Workers : 20 000 fichiers par version
VIDEOS_6S = set((Path(__file__).resolve().parent / "videos_6s.txt").read_text(encoding="utf-8").split())
MARGE = 24 * 1024 * 1024                 # on vise moins de 24 Mio par segment

RE_EP = re.compile(r"^MLP_Visual_Academy_E(\d\d)_(.+?)(_sans_sous_titres)?\.mp4$", re.I)
RE_EP_SRT = re.compile(r"^MLP_Visual_Academy_E(\d\d)_.+\.srt$", re.I)
RE_EP_NARR = re.compile(r"^MLP_Visual_Academy_E(\d\d)_.+_narration\.md$", re.I)
RE_EP_DOSSIER = re.compile(r"^E(\d\d)_dossier_pedagogique\.md$", re.I)
RE_SE = re.compile(r"^MLP_V2_S(\d\d)_(?!documents)(.+?)(_sans_sous_titres)?\.mp4$", re.I)
RE_SE_SRT = re.compile(r"^MLP_V2_S(\d\d)_.+\.srt$", re.I)
RE_SE_NARR = re.compile(r"^MLP_V2_S(\d\d)_.+_narration\.md$", re.I)
RE_SE_DOC = re.compile(r"^seance(\d\d)_(cours|exercices|tp|synthese|projet|note|diaporama|grille|memoire|bilan|sujets|corriges)\.pdf$", re.I)
RE_SE_ZIP = re.compile(r"^MLP_V2_S(\d\d)_documents\.zip$", re.I)
RE_SE_DOSSIER = re.compile(r"^seance(\d\d)$", re.I)
# Autres modules du parcours : DLVA_M<k>_S<nn>_...
RE_MOD = re.compile(r"^DLVA_(M\d+)_S(\d\d)_(.+)$", re.I)
RE_MOD_DOSSIER = re.compile(r"^DLVA_(M\d+)_S(\d\d)$", re.I)
MLP = "mlp"                              # identifiant du module 1 (noms de fichiers historiques)


# ----------------------------------------------------------------------------- outils
def info(msg):
    print(msg, flush=True)


def outil(nom):
    chemin = shutil.which(nom)
    if not chemin:
        sys.exit(f"[ERREUR] {nom} introuvable. Sous Windows : winget install Gyan.FFmpeg, "
                 f"puis rouvrir PowerShell.")
    return chemin


def pandoc_cmd():
    p = shutil.which("pandoc")
    if p:
        return [p]
    q = shutil.which("quarto")
    if q:
        base = Path(q).resolve().parent
        for c in (base / "tools" / "pandoc.exe", base / "tools" / "x86_64" / "pandoc.exe",
                  base / "tools" / "pandoc", base / "tools" / "x86_64" / "pandoc"):
            if c.exists():
                return [str(c)]
        return [q, "pandoc"]
    return None


def md_vers_html(texte, pandoc):
    if pandoc:
        try:
            r = subprocess.run(pandoc + ["-f", "markdown", "-t", "html", "--mathml",
                                         "--shift-heading-level-by=1"],
                               input=texte.encode("utf-8"), capture_output=True, timeout=120)
            if r.returncode == 0:
                return r.stdout.decode("utf-8")
        except (OSError, subprocess.SubprocessError):
            pass
    return "<pre class='brut'>" + html.escape(texte) + "</pre>"


def sans_titre(texte):
    """Retire le premier titre de niveau 1 (il répète le titre de la page)."""
    lignes = texte.splitlines()
    for i, l in enumerate(lignes):
        if l.strip():
            return "\n".join(lignes[i + 1:]) if l.startswith("# ") else texte
    return texte


def lire(p):
    return Path(p).read_text(encoding="utf-8-sig", errors="replace")


def duree(ffprobe, f):
    r = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", str(f)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def fmt_duree(s):
    s = int(round(s))
    return f"{s // 60} min {s % 60:02d} s" if s >= 60 else f"{s} s"


def fmt_taille(n):
    return f"{n / 1024 / 1024:.1f} Mo".replace(".", ",") if n >= 1024 * 1024 else f"{max(1, n // 1024)} Ko"


def srt_vers_vtt(texte):
    lignes = []
    for l in texte.replace("\r\n", "\n").split("\n"):
        if "-->" in l:
            l = re.sub(r"(\d\d:\d\d:\d\d),(\d\d\d)", r"\1.\2", l)
        lignes.append(l)
    return "WEBVTT\n\n" + "\n".join(lignes).strip() + "\n"


def plus_recent(liste):
    return max(liste, key=lambda p: p.stat().st_mtime) if liste else None


def joli(nom):
    t = nom.replace("_", " ").strip()
    return t[:1].upper() + t[1:]


def titre_dossier(texte):
    for l in texte.splitlines():
        if l.startswith("# "):
            t = l[2:].strip()
            t = re.sub(r"^(MLP Visual Academy\s*[—:-]\s*)?(É|E)pisode\s*\d+\s*[—:.-]\s*", "", t)
            return t.strip(" *") or None
    return None


# ----------------------------------------------------------------------------- inventaire
def inventaire(sources):
    """ep[code] ; se[(module, code)], module valant « mlp » ou « m0 », « m2 »..."""
    ep, se = {}, {}
    def e(n): return ep.setdefault(n, {"films": [], "propres": [], "srt": [], "narr": [], "dossier": []})
    def s(n, mod=MLP):
        return se.setdefault((mod, n), {"films": [], "propres": [], "srt": [], "narr": [], "docs": {}, "zip": [], "progs": {}})
    for src in sources:
        racine = Path(src)
        if not racine.exists():
            sys.exit(f"[ERREUR] Dossier introuvable : {racine}")
        for f in racine.rglob("*"):
            if not f.is_file() or "site" in f.relative_to(racine).parts[:1]:
                continue
            n = f.name
            if m := RE_MOD.match(n):
                d, reste = s(m[2], m[1].lower()), m[3]
                bas = reste.lower()
                if bas == "documents.zip":
                    d["zip"].append(f)
                elif mm := re.fullmatch(r"(cours|exercices|tp|synthese|projet|note|diaporama|grille|memoire|bilan|sujets|corriges)\.pdf", bas):
                    d["docs"].setdefault(mm[1], []).append(f)
                elif bas.endswith("_narration.md"):
                    d["narr"].append(f)
                elif bas.endswith(".srt"):
                    d["srt"].append(f)
                elif bas.endswith(".mp4"):
                    (d["propres"] if bas.endswith("_sans_sous_titres.mp4") else d["films"]).append(f)
                continue
            if f.suffix.lower() in (".r", ".py", ".csv", ".txt", ".gz") and (m := RE_MOD_DOSSIER.match(f.parent.name)):
                s(m[2], m[1].lower())["progs"].setdefault(n, []).append(f)
                continue
            if m := RE_EP.match(n):
                (e(m[1])["propres"] if m[3] else e(m[1])["films"]).append(f)
            elif m := RE_EP_NARR.match(n):
                e(m[1])["narr"].append(f)
            elif m := RE_EP_SRT.match(n):
                e(m[1])["srt"].append(f)
            elif m := RE_EP_DOSSIER.match(n):
                e(m[1])["dossier"].append(f)
            elif m := RE_SE.match(n):
                (s(m[1])["propres"] if m[3] else s(m[1])["films"]).append(f)
            elif m := RE_SE_NARR.match(n):
                s(m[1])["narr"].append(f)
            elif m := RE_SE_SRT.match(n):
                s(m[1])["srt"].append(f)
            elif m := RE_SE_DOC.match(n):
                s(m[1])["docs"].setdefault(m[2].lower(), []).append(f)
            elif m := RE_SE_ZIP.match(n):
                s(m[1])["zip"].append(f)
            elif f.suffix.lower() in (".r", ".py", ".csv", ".txt", ".gz") and (m := RE_SE_DOSSIER.match(f.parent.name)):
                s(m[1])["progs"].setdefault(n, []).append(f)
    return ep, se


# ----------------------------------------------------------------------------- vidéo
def liste_video(dossier):
    """Nom de la liste de lecture. Les vidéos de videos_6s.txt gardent leur premier découpage (6 s) : les refaire doublerait
    la taille du dépôt Git, qui conserve tout. Les nouvelles vidéos sont en morceaux d'environ 14 s, soit deux fois moins de fichiers."""
    return "index.m3u8" if dossier.name in VIDEOS_6S else "film.m3u8"


def decouper(ffmpeg, ffprobe, film, dossier, recoder=False):
    """Découpe un film en HLS dans `dossier`. Renvoie la durée en secondes."""
    liste = liste_video(dossier); pas, morceau = ("6", "seg_%04d.ts") if liste == "index.m3u8" else ("14", "p_%04d.ts")
    dossier.mkdir(parents=True, exist_ok=True)
    marque = dossier / "source.json"
    st = film.stat()
    signe = {"fichier": film.name, "taille": st.st_size, "date": int(st.st_mtime), "recode": recoder}
    if marque.exists() and (dossier / liste).exists():
        try:
            ancien = json.loads(marque.read_text(encoding="utf-8"))
            if {k: ancien.get(k) for k in signe} == signe:
                return ancien.get("duree", duree(ffprobe, film))
        except ValueError:
            pass
    for vieux in dossier.glob("*.ts"):
        vieux.unlink()
    d = duree(ffprobe, film)

    def lancer(reencoder):
        cmd = [ffmpeg, "-v", "error", "-y", "-i", str(film), "-map", "0:v:0", "-map", "0:a?"]
        if reencoder:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                    "-g", "180", "-keyint_min", "180", "-sc_threshold", "0",
                    "-c:a", "aac", "-b:a", "128k"]
        else:
            cmd += ["-c", "copy"]
        cmd += ["-f", "hls", "-hls_time", pas, "-hls_playlist_type", "vod",
                "-hls_segment_filename", str(dossier / morceau), str(dossier / liste)]
        subprocess.run(cmd, check=True)

    lancer(recoder)
    if not recoder and any(p.stat().st_size > MARGE for p in dossier.glob("*.ts")):
        info(f"   segments trop gros pour {film.name} : réencodage (plus long)")
        for vieux in dossier.glob("*.ts"):
            vieux.unlink()
        lancer(True)
        signe["recode"] = True
    subprocess.run([ffmpeg, "-v", "error", "-y", "-ss", f"{max(1.0, d * 0.12):.2f}", "-i", str(film),
                    "-frames:v", "1", "-vf", "scale=960:-2", "-q:v", "4", str(dossier / "affiche.jpg")],
                   check=True)
    signe["duree"] = d
    marque.write_text(json.dumps(signe, ensure_ascii=False), encoding="utf-8")
    return d


# ----------------------------------------------------------------------------- gabarit
def page(cat, titre, corps, prof, classe=""):
    r = "../" * prof
    t = html.escape(titre)
    return dossiers(f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{t}</title>
<meta name="description" content="{html.escape(cat['accroche'])}">
<meta name="theme-color" content="#0A0F24">
<link rel="icon" href="{r}assets/icone.svg" type="image/svg+xml">
<link rel="stylesheet" href="{r}assets/style.css">
</head>
<body class="{classe}">
<a class="evitement" href="#contenu">Aller au contenu</a>
<header class="entete">
  <a class="marque" href="{r}index.html"><img src="{r}assets/icone.svg" alt="" width="34" height="34"><span>{html.escape(cat['titre_site'])}</span></a>
  <nav aria-label="Navigation principale">
    <a href="{r}index.html#parcours">Parcours</a>
    <a href="{r}index.html#cours">Cours MLP</a>
    <a href="{r}index.html#serie">Série MLP</a>
    <a href="{r}videotheque/index.html">Vidéothèque</a>
    <a href="{r}a-propos/index.html">À propos</a>
  </nav>
</header>
<main id="contenu">
{corps}
</main>
<footer class="pied">
  <p><strong>{html.escape(cat['auteur'])}</strong> · {html.escape(cat['institution'])}</p>
  <p><a href="{html.escape(cat['youtube'])}" rel="noopener">▶ {html.escape(cat['signature'])}</a></p>
</footer>
<script src="{r}assets/hls.light.min.js" defer></script>
<script src="{r}assets/lecteur.js" defer></script>
</body>
</html>
""")



def dossiers(texte):
    """Liens vers des dossiers (« e05/ ») plutôt que « e05/index.html » : pas de redirection chez Cloudflare."""
    return re.sub(r'href="([^"#]*?)index\.html', lambda m: 'href="' + (m[1] or "./"), texte)


def lecteur(media_rel, affiche_rel, vtt_rel, titre):
    piste = (f'<track kind="subtitles" srclang="fr" label="Français" src="{vtt_rel}" default>'
             if vtt_rel else "")
    return f"""<figure class="ecran">
  <video controls playsinline preload="metadata" poster="{affiche_rel}" data-hls="{media_rel}" aria-label="{html.escape(titre)}">
    {piste}
  </video>
  <figcaption class="commandes" aria-label="Vitesse de lecture">
    <span>Vitesse</span>
    <button type="button" data-vitesse="0.75">0,75×</button>
    <button type="button" data-vitesse="1" aria-pressed="true">1×</button>
    <button type="button" data-vitesse="1.25">1,25×</button>
    <button type="button" data-vitesse="1.5">1,5×</button>
    <span class="reprise" hidden>Reprise à l'endroit où vous vous étiez arrêté.</span>
  </figcaption>
  <p class="erreur-video" hidden>Ce navigateur ne lit pas la vidéo. Essayez une version récente de Firefox, Chrome, Edge ou Safari.</p>
</figure>"""


def avertissement(cat, cle):
    """Encadré « données simulées » (ou autre mise en garde) déclaré dans catalogue.json."""
    a = cat.get("avertissements", {}).get(cle)
    if not a:
        return ""
    return (f"<p class='avertissement' role='note'><strong>{html.escape(a['titre'])}</strong> "
            f"{html.escape(a['texte'])}</p>")


def modules_du_catalogue(cat):
    mods = cat.get("modules") or [{"id": MLP, "numero": 1, "titre": "Le perceptron multicouche", "resume": ""}]
    return {m["id"].lower(): m for m in mods}


def reseau_svg():
    """Motif de l'accueil : un réseau 3-4-4-1 aux couleurs de la charte des films."""
    xs = [60, 190, 320, 450]
    tailles = [3, 4, 4, 1]
    couleurs = ["var(--c-x)", "var(--c-a)", "var(--c-a)", "var(--c-y)"]
    pts = []
    for x, n in zip(xs, tailles):
        h = 250
        pts.append([(x, 40 + h * (k + 0.5) / n) for k in range(n)])
    aretes, k = [], 0
    for l in range(3):
        for (x1, y1) in pts[l]:
            for (x2, y2) in pts[l + 1]:
                aretes.append(f'<line x1="{x1}" y1="{y1:.1f}" x2="{x2}" y2="{y2:.1f}" class="arete" style="--i:{k % 9}"/>')
                k += 1
    noeuds = []
    for l, col in enumerate(pts):
        for (x, y) in col:
            noeuds.append(f'<circle cx="{x}" cy="{y:.1f}" r="15" stroke="{couleurs[l]}" class="noeud"/>')
    return ('<svg class="motif" viewBox="0 0 510 330" role="img" aria-label="Un perceptron multicouche à quatre couches">'
            + "".join(aretes) + "".join(noeuds) + "</svg>")


def bandeau_videotheque():
    """Rubrique de l'accueil vers /videotheque/, section construite à part par videotheque/construire_videotheque.py."""
    films = [("v059", "attention", "Le mécanisme d'attention"), ("v055", "arbres-et-forets", "Arbres et forêts aléatoires"),
             ("v056", "ridge-et-lasso", "Ridge et Lasso"), ("v109", "equilibre-de-nash", "L'équilibre de Nash")]
    v = "".join(f"<li><a href='videotheque/{a}/'><img src='media/{n}/l-fr/affiche.jpg' alt='' loading='lazy' width='480' height='270'>"
                f"<span class='n'></span><span class='t'>{html.escape(t)}</span><span class='m'></span></a></li>" for n, a, t in films)
    return f"""<section id="videotheque" class="rubrique partie-y">
  <h2>La vidéothèque</h2>
  <p class="chapo">Une idée difficile en sept minutes, ou en une seule : statistique, économétrie, apprentissage automatique, économie. En français et en anglais.</p>
  <ul class="vignettes">{v}</ul>
  <p class="actions"><a class="bouton second" href="videotheque/">Ouvrir la vidéothèque</a></p>
</section>"""


# ----------------------------------------------------------------------------- construction
def encadre_video(sortie, dp, r):
    """Encadré « À voir en vidéo » d'une séance ou d'un épisode (videotheque/encadres.py) ; vide si aucun film n'est lié."""
    ici = str(Path(__file__).resolve().parent / "videotheque")
    if ici not in sys.path:
        sys.path.insert(0, ici)
    from encadres import encadre
    return encadre(dp.relative_to(sortie).as_posix(), r)


def construire(args):
    ffmpeg, ffprobe = outil("ffmpeg"), outil("ffprobe")
    pandoc = pandoc_cmd()
    cat = json.loads(lire(ICI / "catalogue.json"))
    sortie = Path(args.sortie).resolve()
    media = sortie / "media"
    sortie.mkdir(parents=True, exist_ok=True)

    ep, se = inventaire(args.source)
    info(f"Trouvé : {len(ep)} épisode(s), {len(se)} séance(s).")

    # fichiers fixes
    for p in (ICI / "gabarit").iterdir():
        dest = sortie / p.name
        if p.is_dir():
            shutil.copytree(p, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dest)

    def partie_de(num):
        for p in cat["parties"]:
            if p["de"] <= num <= p["a"]:
                return p
        return {"lettre": "?", "titre": "", "couleur": "x"}

    # ------------------------------------------------------------ épisodes
    episodes = {}
    for code in sorted(ep):
        d = ep[code]
        num = int(code)
        srt = plus_recent(d["srt"])
        propre, sous = plus_recent(d["propres"]), plus_recent(d["films"])
        film = propre if (propre and srt) else (sous or propre)
        if not film:
            info(f"[ATTENTION] E{code} : documents trouvés mais pas de film, épisode ignoré.")
            continue
        info(f"E{code} : {film.name}")
        dm = media / f"e{code}"
        dur = decouper(ffmpeg, ffprobe, film, dm, args.recoder)
        vtt = None
        if srt and film is propre:
            (dm / "sous-titres.vtt").write_text(srt_vers_vtt(lire(srt)), encoding="utf-8")
            vtt = "sous-titres.vtt"
        dossier = plus_recent(d["dossier"])
        narr = plus_recent(d["narr"])
        texte_dossier = lire(dossier) if dossier else ""
        titre = (cat["episodes"].get(code) or titre_dossier(texte_dossier)
                 or joli(RE_EP.match(film.name)[2]))
        episodes[num] = {"code": code, "titre": titre, "duree": dur, "partie": partie_de(num),
                         "vtt": vtt, "srt": srt, "dossier": texte_dossier,
                         "narration": lire(narr) if narr else ""}

    nums = sorted(episodes)
    for i, num in enumerate(nums):
        e = episodes[num]
        p = e["partie"]
        dp = sortie / "episodes" / f"e{e['code']}"
        dp.mkdir(parents=True, exist_ok=True)
        m = f"../../media/e{e['code']}/"
        corps = [f"""<nav class="ariane" aria-label="Fil d'Ariane"><a href="../../index.html">Accueil</a> › <a href="../../index.html#serie">Série MLP</a> › <a href="../../index.html#partie-{p['lettre']}">Partie {p['lettre']}</a> › Épisode {e['code']}</nav>
<article class="fiche partie-{p['couleur']}">
<p class="surtitre">Épisode {e['code']} · Partie {p['lettre']} · {fmt_duree(e['duree'])}</p>
<h1>{html.escape(e['titre'])}</h1>
{avertissement(cat, 'e' + e['code'])}
{lecteur(m + liste_video(Path(m)), m + 'affiche.jpg', (m + e['vtt']) if e['vtt'] else None, e['titre'])}
<nav class="suite" aria-label="Épisodes voisins">"""]
        if i > 0:
            a = episodes[nums[i - 1]]
            corps.append(f'<a class="prec" href="../e{a["code"]}/index.html">← Épisode {a["code"]} · {html.escape(a["titre"])}</a>')
        if i < len(nums) - 1:
            b = episodes[nums[i + 1]]
            corps.append(f'<a class="suiv" href="../e{b["code"]}/index.html">Épisode {b["code"]} · {html.escape(b["titre"])} →</a>')
        corps.append("</nav>")
        if (video := encadre_video(sortie, dp, "../../")):
            corps.append(video)
        if e["narration"]:
            corps.append(f"<details class='bloc'><summary>Transcription minutée</summary>{md_vers_html(sans_titre(e['narration']), pandoc)}</details>")
        if e["dossier"]:
            corps.append(f"<details class='bloc'><summary>Dossier pédagogique</summary><div class='texte'>{md_vers_html(sans_titre(e['dossier']), pandoc)}</div></details>")
        if e["srt"]:
            shutil.copy2(e["srt"], dp / "sous-titres.srt")
            corps.append("<p class='telecharger'><a href='sous-titres.srt' download>Télécharger les sous-titres (.srt)</a></p>")
        corps.append("</article>")
        (dp / "index.html").write_text(page(cat, f"Épisode {e['code']} — {e['titre']} · {cat['titre_site']}",
                                            "\n".join(corps), 2), encoding="utf-8")

    # ------------------------------------------------------------ séances (tous modules)
    modules = modules_du_catalogue(cat)
    for (mod, _c) in sorted(se):
        if mod not in modules:
            info(f"[ATTENTION] Module {mod.upper()} absent de catalogue.json (rubrique « modules ») : "
                 f"publié sous le titre « Module {mod[1:]} ».")
            modules[mod] = {"id": mod, "numero": int(mod[1:]), "titre": f"Module {mod[1:]}", "resume": ""}

    def conf_seances(mod):
        return cat["seances"] if mod == MLP else modules[mod].get("seances", {})

    def numero(mod, k):
        """Séances du module MLP : 1 à 8 ; autres modules : 0.1, 0.2... (pas de confusion avec le module 1)."""
        return str(k) if mod == MLP else f"{modules[mod]['numero']}.{k}"

    def nb_prevu(mod):
        return 8 if mod == MLP else modules[mod].get("nb_seances")

    def lieu(mod, code):
        """(dossier de la page, dossier des médias, profondeur, clé d'avertissement)"""
        if mod == MLP:
            return sortie / "seances" / f"s{code}", media / f"s{code}", 2, f"s{code}"
        return sortie / "modules" / mod / f"s{code}", media / f"{mod}-s{code}", 3, f"{mod}-s{code}"

    seances = {}
    for (mod, code) in sorted(se):
        d = se[(mod, code)]
        n = str(int(code))
        conf = conf_seances(mod).get(n, {"titre": f"Séance {n}", "episodes_lies": []})
        srt = plus_recent(d["srt"])
        propre, sous = plus_recent(d["propres"]), plus_recent(d["films"])
        film = propre if (propre and srt) else (sous or propre)
        dur, vtt = 0.0, None
        dp, dm, prof, cle = lieu(mod, code)
        if film:
            info(f"{'' if mod == MLP else mod.upper() + ' '}S{code} : {film.name}")
            dur = decouper(ffmpeg, ffprobe, film, dm, args.recoder)
            if srt and film is propre:
                (dm / "sous-titres.vtt").write_text(srt_vers_vtt(lire(srt)), encoding="utf-8")
                vtt = "sous-titres.vtt"
        (dp / "docs").mkdir(parents=True, exist_ok=True)
        docs = []
        for spec in cat["documents_seance"]:
            cle_doc = spec["suffixe"].split(".")[0]
            f = plus_recent(d["docs"].get(cle_doc, []))
            if f:
                docs.append((conf.get("libelles", {}).get(cle_doc, spec["libelle"]), f))
        progs = [plus_recent(v) for k, v in sorted(d["progs"].items())]
        arch = plus_recent(d["zip"])
        liens = []
        sorte = {".r": "Programme R", ".py": "Programme Python", ".csv": "Données", ".gz": "Données (compressées)", ".txt": "Texte"}
        progs_l = [(sorte.get(f.suffix.lower(), f.name), f) for f in progs]
        for libelle, f in docs + progs_l + ([("Archive des sources (zip)", arch)] if arch else []):
            if f.stat().st_size > LIMITE_FICHIER:
                info(f"[ATTENTION] {f.name} dépasse 25 Mio : non publié (Cloudflare le refuserait).")
                continue
            shutil.copy2(f, dp / "docs" / f.name)
            liens.append((libelle, f.name, f.stat().st_size))
        seances[(mod, int(code))] = {
            "mod": mod, "code": code, "titre": conf["titre"], "duree": dur, "film": bool(film),
            "liens": liens, "lies": conf.get("episodes_lies", []), "vtt": vtt, "en": conf.get("en"),
            "dp": dp, "dm": dm, "prof": prof, "cle": cle,
            "narration": lire(plus_recent(d["narr"])) if d["narr"] else ""}

    for (mod, num), s in sorted(seances.items()):
        dp, r = s["dp"], "../" * s["prof"]
        mo = modules[mod]
        m = f"{r}media/{s['dm'].name}/"
        total = nb_prevu(mod)
        if mod == MLP:
            ariane = f'<a href="{r}index.html#cours">Module {mo["numero"]} · Cours MLP</a>'
        else:
            ariane = f'<a href="../index.html">Module {mo["numero"]} · {html.escape(mo["titre"])}</a>'
        nn = numero(mod, num)
        corps = [f"""<nav class="ariane" aria-label="Fil d'Ariane"><a href="{r}index.html">Accueil</a> › {ariane} › Séance {nn}</nav>
<article class="fiche seance">
<p class="surtitre">Module {mo['numero']} · Séance {nn}{(' sur ' + str(total)) if total else ''}{(' · ' + fmt_duree(s['duree'])) if s['film'] else ''}</p>
<h1>{html.escape(s['titre'])}</h1>
{avertissement(cat, s['cle'])}"""]
        if s["en"]:
            corps.append(f"<p class='chapo'><a href='{r}{s['en']}index.html' lang='en' hreflang='en'>English version of this session</a></p>")
        if s["film"]:
            corps.append(lecteur(m + liste_video(s["dm"]), m + "affiche.jpg", (m + s["vtt"]) if s["vtt"] else None, s["titre"]))
        elif not mo.get("sans_video"):
            corps.append("<p class='vide'>La vidéo de cette séance n'est pas encore publiée.</p>")
        if s["liens"]:
            corps.append("<section class='bloc'><h2>Documents de la séance</h2><ul class='documents'>")
            for libelle, nom, taille in s["liens"]:
                corps.append(f"<li><a href='docs/{html.escape(nom)}' download>{html.escape(libelle)}</a> <span>{html.escape(nom)} · {fmt_taille(taille)}</span></li>")
            corps.append("</ul></section>")
        lies = [k for k in s["lies"] if k in episodes]
        if lies:
            corps.append("<section class='bloc'><h2>Pour revoir une étape</h2><p class='chapo'>Les épisodes de la série dont cette séance reprend des scènes.</p><ul class='documents'>")
            for k in lies:
                e = episodes[k]
                corps.append(f"<li><a href='{r}episodes/e{e['code']}/index.html'>Épisode {e['code']} · {html.escape(e['titre'])}</a> <span>{fmt_duree(e['duree'])}</span></li>")
            corps.append("</ul></section>")
        if (video := encadre_video(sortie, dp, r)):
            corps.append(video)
        if s["narration"]:
            corps.append(f"<details class='bloc'><summary>Transcription minutée</summary>{md_vers_html(sans_titre(s['narration']), pandoc)}</details>")
        corps.append("</article>")
        (dp / "index.html").write_text(page(cat, f"Séance {nn} — {s['titre']} · {cat['titre_site']}",
                                            "\n".join(corps), s["prof"]), encoding="utf-8")

    def liste_seances(mod, prefixe_lien):
        """Liste numérotée des séances d'un module (séances absentes : « à venir »)."""
        conf = conf_seances(mod)
        nums = set(int(k) for k in conf) | {k for (mm, k) in seances if mm == mod}
        total = nb_prevu(mod) or (max(nums) if nums else 0)
        lignes = []
        for k in range(1, max([total] + list(nums)) + 1):
            titre = conf.get(str(k), {}).get("titre", f"Séance {numero(mod, k)}")
            s = seances.get((mod, k))
            if s:
                meta = fmt_duree(s["duree"]) if s["film"] else "documents seulement"
                lignes.append(f"<li><a href='{prefixe_lien}s{k:02d}/index.html'><span class='num'>{numero(mod, k)}</span><span class='t'>{html.escape(titre)}</span><span class='m'>{meta}</span></a></li>")
            else:
                lignes.append(f"<li class='absent'><span class='num'>{numero(mod, k)}</span><span class='t'>{html.escape(titre)}</span><span class='m'>à venir</span></li>")
        return "\n".join(lignes)

    # ------------------------------------------------------------ pages des autres modules
    en_ligne = {mod for (mod, _k) in seances}
    for mod, mo in modules.items():
        if mod == MLP or mod not in en_ligne:
            continue
        dmod = sortie / "modules" / mod
        dmod.mkdir(parents=True, exist_ok=True)
        corps = f"""<nav class="ariane" aria-label="Fil d'Ariane"><a href="../../index.html">Accueil</a> › <a href="../../index.html#parcours">Parcours</a> › Module {mo['numero']}</nav>
<article class="fiche">
<p class="surtitre">Module {mo['numero']}</p>
<h1>{html.escape(mo['titre'])}</h1>
<p class="chapo">{html.escape(mo.get('resume', ''))}</p>
<ol class="seances">
{liste_seances(mod, '')}
</ol>
</article>"""
        (dmod / "index.html").write_text(page(cat, f"Module {mo['numero']} — {mo['titre']} · {cat['titre_site']}", corps, 2),
                                         encoding="utf-8")

    # ------------------------------------------------------------ accueil
    total_ep = sum(e["duree"] for e in episodes.values())
    nb_videos = len(episodes) + sum(1 for s in seances.values() if s["film"])
    ordre = sorted(modules.values(), key=lambda m_: m_["numero"])
    cartes = []
    for mo in ordre:
        mod = mo["id"].lower()
        if mod == MLP:
            n_s = sum(1 for (mm, _k) in seances if mm == MLP)
            statut, lien = f"{n_s} séance{'s' if n_s > 1 else ''} · {len(episodes)} épisode{'s' if len(episodes) > 1 else ''}", "#cours"
        elif mod in en_ligne:
            n_s = sum(1 for (mm, _k) in seances if mm == mod)
            statut, lien = f"{n_s} séance{'s' if n_s > 1 else ''} en ligne", f"modules/{mod}/index.html"
        else:
            statut, lien = "en préparation", None
        interieur = (f"<span class='num'>{mo['numero']}</span><span class='t'>{html.escape(mo['titre'])}</span>"
                     f"<span class='r'>{html.escape(mo.get('resume', ''))}</span><span class='m'>{statut}</span>")
        cartes.append(f"<li><a href='{lien}'>{interieur}</a></li>" if lien else f"<li class='prepa'>{interieur}</li>")
    c = [f"""<section class="une">
  <div class="une-texte">
    <p class="surtitre">{len(ordre)} modules · {nb_videos} vidéo{'s' if nb_videos > 1 else ''} en ligne</p>
    <h1>{html.escape(cat['titre_site'])}</h1>
    <p class="accroche">{html.escape(cat['accroche'])}</p>
    <p>{html.escape(cat['presentation'])}</p>
    <p class="actions"><a class="bouton" href="#cours">Commencer : le cours MLP</a> <a class="bouton second" href="#parcours">Voir le parcours</a> <a class="bouton second" href="en/index.html" lang="en" hreflang="en">In English</a></p>
  </div>
  {reseau_svg()}
</section>
<section id="parcours" class="rubrique">
  <h2>Le parcours</h2>
  <p class="chapo">{html.escape(cat.get('parcours', ''))}</p>
  <p class="actions"><a class="bouton second" href="plan/index.html">Par où commencer ? Trois plans de semestre</a></p>
  <ol class="modules">
{chr(10).join(cartes)}
  </ol>
</section>
{bandeau_videotheque()}
<section id="cours" class="rubrique">
  <h2><small>Module 1 ·</small> Le cours en huit séances</h2>
  <p class="chapo">Une séance par semaine : une vidéo d'environ 30 minutes, un chapitre de cours, des exercices corrigés, un TP en R et en Python, une fiche de synthèse.</p>
  <ol class="seances">
{liste_seances(MLP, 'seances/')}
</ol>
</section>
<section id="serie" class="rubrique">
  <h2><small>Module 1 ·</small> La série en vingt-quatre épisodes</h2>
  <p class="chapo">Des films de 10 minutes, une notion chacun : pour découvrir le perceptron multicouche, ou pour revoir une étape d'une séance{(' · ' + (str(round(total_ep / 3600, 1)).replace('.', ',') + ' h' if total_ep >= 3600 else str(round(total_ep / 60)) + ' min') + ' de film en ligne') if total_ep else ''}.</p>"""]
    for p in cat["parties"]:
        c.append(f"<section id='partie-{p['lettre']}' class='partie partie-{p['couleur']}'><h3><span class='lettre'>{p['lettre']}</span> {html.escape(p['titre'])} <small>épisodes {p['de']} à {p['a']}</small></h3><ul class='vignettes'>")
        for k in range(p["de"], p["a"] + 1):
            e = episodes.get(k)
            if e:
                c.append(f"<li><a href='episodes/e{e['code']}/index.html'><img src='media/e{e['code']}/affiche.jpg' alt='' loading='lazy' width='480' height='270'><span class='n'>{e['code']}</span><span class='t'>{html.escape(e['titre'])}</span><span class='m'>{fmt_duree(e['duree'])}</span></a></li>")
            else:
                titre = cat["episodes"].get(f"{k:02d}", "")
                c.append(f"<li class='absent'><span class='n'>{k:02d}</span><span class='t'>{html.escape(titre) or 'Épisode non publié'}</span><span class='m'>à venir</span></li>")
        c.append("</ul></section>")
    c.append("</section><section class='rubrique regles'><h2>Les règles, dans tous les modules</h2><ol>")
    for r in cat["regles"]:
        c.append(f"<li>{html.escape(r)}</li>")
    c.append("</ol></section>")
    (sortie / "index.html").write_text(page(cat, f"{cat['titre_site']} — {cat['accroche']}", "\n".join(c), 0, "accueil"),
                                       encoding="utf-8")

    # ------------------------------------------------------------ à propos, 404
    (sortie / "a-propos").mkdir(exist_ok=True)
    legende = [("x", "entrées x", "cyan"), ("w", "poids w", "ambre"), ("b", "biais b", "rose"),
               ("z", "pré-activations z", "violet"), ("a", "activations a", "vert"),
               ("y", "sortie ŷ", "or"), ("g", "gradients", "rouge")]
    apropos = ["<article class='fiche'><h1>À propos</h1>",
               f"<p>{html.escape(cat['presentation'])}</p>",
               "<h2>Le code des couleurs</h2><p>Dans tous les films, une couleur désigne toujours la même grandeur.</p><ul class='legende'>"]
    apropos += [f"<li><span class='pastille c-{k}'></span>{html.escape(n)} <small>{html.escape(c_)}</small></li>" for k, n, c_ in legende]
    apropos.append(f"""</ul>
<h2>Regarder les films</h2>
<p>Les vidéos sont découpées en petits segments et lues progressivement, comme sur les grandes plateformes : elles démarrent vite, même avec une connexion modeste, et la lecture reprend là où vous vous êtes arrêté sur le même appareil. Les sous-titres français s'activent ou se désactivent depuis le lecteur.</p>
<h2>Auteur</h2>
<p>{html.escape(cat['auteur'])}, {html.escape(cat['institution'])}. Chaîne YouTube : <a href="{html.escape(cat['youtube'])}" rel="noopener">{html.escape(cat['signature'])}</a>.</p>
</article>""")
    (sortie / "a-propos" / "index.html").write_text(page(cat, f"À propos · {cat['titre_site']}", "\n".join(apropos), 1),
                                                    encoding="utf-8")
    (sortie / "404.html").write_text(page(cat, f"Page introuvable · {cat['titre_site']}",
                                          "<article class='fiche'><h1>Page introuvable</h1><p>Cette adresse ne correspond à aucune page. <a href='/index.html'>Revenir à l'accueil</a>.</p></article>", 0),
                                     encoding="utf-8")

    # ------------------------------------------------------------ contrôles Cloudflare
    elements = list(sortie.rglob("*"))
    fichiers = [f for f in elements if f.is_file()]
    gros = [f for f in fichiers if f.stat().st_size > LIMITE_FICHIER]
    total = sum(f.stat().st_size for f in fichiers)
    info(f"\nSite : {sortie}")
    info(f"  {len(fichiers)} fichiers et {len(elements) - len(fichiers)} dossiers "
         f"(limite Cloudflare : {LIMITE_NB} éléments), {total / 1024 / 1024:.0f} Mo au total")
    for f in gros:
        info(f"  [ERREUR] {f.relative_to(sortie)} dépasse 25 Mio")
    if len(elements) > LIMITE_NB or gros:
        sys.exit("[ERREUR] Le site ne respecte pas les limites de Cloudflare Workers.")
    info("  [OK] Limites de Cloudflare respectées (25 Mio par fichier, 20 000 fichiers).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Construit le site Deep Learning Visual Academy.")
    ap.add_argument("--source", action="append", required=True,
                    help="dossier contenant les films et documents (option répétable)")
    ap.add_argument("--sortie", default=str(ICI / "site"), help="dossier du site (défaut : site)")
    ap.add_argument("--recoder", action="store_true",
                    help="réencoder toutes les vidéos (plus lent ; seulement si la lecture pose problème)")
    construire(ap.parse_args())
