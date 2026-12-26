"""Pages anglaises des séances traduites : site/en/<module>/<séance>/. À lancer après construire.py, depuis n'importe où.

    python generateur/en/construire_en.py site dossier_de_livraison      (ffmpeg et Pandoc)

Le dossier de livraison contient <code>/video.mp4 (sans sous-titres), video.srt, narration.md et docs/. Sans lui, la page est refaite avec les fichiers déjà en place.
Le lien « English version » de la page française vient de la clé "en" de la séance, dans catalogue.json.
"""
import html, json, re, shutil, subprocess, sys
from pathlib import Path
ICI = Path(__file__).resolve().parent; sys.path[:0] = [str(ICI.parent)]; sys.dont_write_bytecode = True
from construire import decouper, dossiers, fmt_taille, lecteur, liste_video, reseau_svg, md_vers_html, outil, pandoc_cmd, sans_titre, srt_vers_vtt
S = Path(sys.argv[1]).resolve(); L = Path(sys.argv[2]) if len(sys.argv) > 2 else None; E = html.escape
T = json.loads((ICI / "seances_en.json").read_text(encoding="utf-8"))
FR_EN = [('srclang="fr" label="Français"', 'srclang="en" label="English"'), ("Vitesse de lecture", "Playback speed"), ("<span>Vitesse</span>", "<span>Speed</span>"), ("0,75×", "0.75×"), ("1,25×", "1.25×"), ("1,5×", "1.5×"),
         ("Reprise à l'endroit où vous vous étiez arrêté.", "Resumed where you left off."), ("Ce navigateur ne lit pas la vidéo. Essayez une version récente de Firefox, Chrome, Edge ou Safari.", "This browser cannot play the video. Try a recent version of Firefox, Chrome, Edge or Safari.")]
for code, s in T.items():
    mod, se = code.split("/"); D = S / "en" / mod / se; M = S / "media" / f"en-{mod}-{se}"; (D / "docs").mkdir(parents=True, exist_ok=True); r = "../../../"; m = f"{r}media/{M.name}/"
    if L and (L / code).exists():
        l = L / code; dur = decouper(outil("ffmpeg"), outil("ffprobe"), l / "video.mp4", M); (M / "sous-titres.vtt").write_text(srt_vers_vtt((l / "video.srt").read_text(encoding="utf-8")), encoding="utf-8")
        for f in (l / "docs").iterdir(): shutil.copy2(f, D / "docs" / f.name)
        (D / "docs" / "narration.md").write_text((l / "narration.md").read_text(encoding="utf-8"), encoding="utf-8")
    if L and s.get("affiche") and (L / code).exists():      # image choisie, à la seconde indiquée
        subprocess.run([outil("ffmpeg"), "-v", "error", "-y", "-ss", str(s["affiche"]), "-i", str(L / code / "video.mp4"), "-frames:v", "1", "-vf", "scale=960:-2", "-q:v", "4", str(M / "affiche.jpg")], check=True)
    dur = json.loads((M / "source.json").read_text())["duree"]; v = lecteur(m + liste_video(M), m + "affiche.jpg", m + "sous-titres.vtt", s["titre"])
    for a, b in FR_EN: assert a in v, a; v = v.replace(a, b)
    min_en = f"{int(dur) // 60} min {int(dur) % 60:02d} s"; fr = f"{r}{'modules/' + mod if mod != 'm1' else 'seances'}/{se}/index.html"
    taille = lambda f: fmt_taille(f.stat().st_size).replace("Mo", "MB").replace("Ko", "KB").replace(",", ".")
    docs = "".join(f"<li><a href='docs/{E(n)}' download>{E(t)}</a> <span>{E(n)} · {taille(D / 'docs' / n)}</span></li>" for t, n in s["docs"])
    num = lambda c: f"{c.split('/')[0][1:]}.{int(c.split('/')[1][1:])}"
    va = lambda k, cl, m1, m2: f'<a class="{cl}" href="{r}en/{s[k]}/index.html">{m1}Session {num(s[k])} · {E(T[s[k]]["titre"])}{m2}</a>' if s.get(k) else ""
    nav = f'<nav class="suite" aria-label="Other sessions in English">{va("precedente", "prec", "← ", "")}{va("suivante", "suiv", "", " →")}</nav>'
    narr = md_vers_html(sans_titre((D / "docs" / "narration.md").read_text(encoding="utf-8")), pandoc_cmd())
    (D / "index.html").write_text(dossiers(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{E(s['titre'])} · Deep Learning Visual Academy</title>
<meta name="description" content="{E(s['resume'])}">
<meta name="theme-color" content="#0A0F24">
<link rel="alternate" hreflang="fr" href="{fr}">
<link rel="icon" href="{r}assets/icone.svg" type="image/svg+xml">
<link rel="stylesheet" href="{r}assets/style.css">
</head>
<body>
<a class="evitement" href="#contenu">Skip to content</a>
<header class="entete">
  <a class="marque" href="{r}en/index.html"><img src="{r}assets/icone.svg" alt="" width="34" height="34"><span>Deep Learning Visual Academy</span></a>
  <nav aria-label="Main navigation">
    <a href="{r}en/index.html">Home</a>
    <a href="{r}videotheque/en/index.html">Video library</a>
    <a href="{r}index.html" hreflang="fr">Course (in French)</a>
    <a href="{fr}" lang="fr" hreflang="fr">Version française</a>
  </nav>
</header>
<main id="contenu">
<article class="fiche seance">
<p class="surtitre">Module {mod[1:]} · Session {mod[1:]}.{int(se[1:])} · {min_en}</p>
<h1>{E(s['titre'])}</h1>
<p class="chapo">{E(s['resume'])}</p>
<p class='avertissement' role='note'><strong>{E(s['note'][0])}</strong> {E(s['note'][1])}</p>
{v}
<section class='bloc'><h2>Session documents</h2><ul class='documents'>{docs}</ul></section>
{nav}
<details class='bloc'><summary>Timed transcript</summary>{narr}</details>
</article>
</main>
<footer class="pied">
  <p><strong>Hicham Kebieche</strong> · University of Béjaïa, Algeria</p>
  <p><a href="https://www.youtube.com/@hichamkebieche2062" rel="noopener">▶ @hichamkebieche2062</a></p>
</footer>
<script src="{r}assets/hls.light.min.js" defer></script>
<script src="{r}assets/lecteur.js" defer></script>
</body>
</html>
"""), encoding="utf-8"); print(code, min_en, len(s["docs"]), "documents")

# ------------------------------------------------------------ accueil anglais
A = json.loads((ICI / "accueil_en.json").read_text(encoding="utf-8"))
def carte(code, s):
    mod, se = code.split("/"); d = json.loads((S / "media" / f"en-{mod}-{se}" / "source.json").read_text())["duree"]
    return f"<li><a href='{mod}/{se}/'><img src='../media/en-{mod}-{se}/affiche.jpg' alt='' loading='lazy' width='480' height='270'><span class='n'>{mod[1:]}.{int(se[1:])}</span><span class='t'>{E(s['titre'])}</span><span class='m'>{int(d) // 60} min {int(d) % 60:02d} s</span></a></li>"
def module(m, t):
    n = sum(1 for c in T if c.startswith(m + "/")); lien = "../index.html#cours" if m == "m1" else f"../modules/{m}/index.html"
    assert (S / lien[3:].split("#")[0]).exists(), lien
    if n and n == sum(1 for d in (S / "modules" / m).glob("s[0-9]*") if d.is_dir()):      # module entièrement traduit : on reste en anglais
        return f"<li><a href='#sessions'><span class='num'>{m[1:]}</span><span class='t'>{E(t)}</span><span class='m'>complete in English</span></a></li>"
    return f"<li><a href='{lien}' hreflang='fr'><span class='num'>{m[1:]}</span><span class='t'>{E(t)}</span><span class='m'>in French{f' · {n} in English' if n else ''}</span></a></li>"
(S / "en" / "index.html").write_text(dossiers(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deep Learning Visual Academy — {E(A['accroche'])}</title>
<meta name="description" content="{E(A['presentation'])}">
<meta name="theme-color" content="#0A0F24">
<link rel="alternate" hreflang="fr" href="../index.html">
<link rel="icon" href="../assets/icone.svg" type="image/svg+xml">
<link rel="stylesheet" href="../assets/style.css">
</head>
<body class="accueil">
<a class="evitement" href="#contenu">Skip to content</a>
<header class="entete">
  <a class="marque" href="./"><img src="../assets/icone.svg" alt="" width="34" height="34"><span>Deep Learning Visual Academy</span></a>
  <nav aria-label="Main navigation">
    <a href="#sessions">Sessions</a>
    <a href="#modules">Modules</a>
    <a href="../videotheque/en/index.html">Video library</a>
    <a href="../index.html" lang="fr" hreflang="fr">Français</a>
  </nav>
</header>
<main id="contenu">
<section class="une">
  <div class="une-texte">
    <p class="surtitre">Free course · University of Béjaïa, Algeria</p>
    <h1>Deep Learning Visual Academy</h1>
    <p class="accroche">{E(A['accroche'])}</p>
    <p>{E(A['presentation'])}</p>
    <p class="actions"><a class="bouton" href="#sessions">Start with a session</a> <a class="bouton second" href="../videotheque/en/index.html">Watch a short film</a></p>
  </div>
  {reseau_svg()}
</section>
<section id="sessions" class="rubrique">
  <h2>Sessions in English</h2>
  <p class="chapo">{E(A['etat'])} Each session has a video with English subtitles, a chapter, exercises with solutions, a lab in R and Python, and a summary sheet.</p>
  <ul class="vignettes">{"".join(carte(c, s) for c, s in sorted(T.items()))}</ul>
</section>
<section class="rubrique">
  <h2>The video library</h2>
  <p class="chapo">One hard idea at a time: statistics, econometrics, machine learning, economics. The films exist in English, and most are short.</p>
  <p class="actions"><a class="bouton second" href="../videotheque/en/index.html">Open the video library</a></p>
</section>
<section id="modules" class="rubrique">
  <h2>The whole course</h2>
  <p class="chapo">Eleven modules, then a section to test yourself. Module 7 is complete in English. The other pages are in French, but formulas, figures and code need few words.</p>
  <ol class="modules">{"".join(module(m, t) for m, t in A["modules"])}</ol>
</section>
<section class="rubrique regles"><h2>How we work</h2><ol>{"".join(f"<li>{E(x)}</li>" for x in A["regles"])}</ol></section>
</main>
<footer class="pied">
  <p><strong>Hicham Kebieche</strong> · University of Béjaïa, Algeria</p>
  <p><a href="https://www.youtube.com/@hichamkebieche2062" rel="noopener">▶ @hichamkebieche2062</a></p>
</footer>
</body>
</html>
"""), encoding="utf-8"); print("accueil anglais :", len(T), "séances")
