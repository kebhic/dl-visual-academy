"""Fabrique site/plan/ (page, PDF, source) à partir de plan.py. Titres et durées sont lus dans les pages déjà construites : à lancer après construire.py.

    python generateur/plan/construire_plan.py site        (Pandoc et LuaLaTeX pour le PDF)
"""
import html, json, re, subprocess, sys
from pathlib import Path
ICI = Path(__file__).resolve().parent; sys.path[:0] = [str(ICI), str(ICI.parent)]; sys.dont_write_bytecode = True
from plan import P, VARIANTE, MEMOIRE, SEMAINE, RESERVES
from construire import page
S = Path(sys.argv[1]); BASE = "https://dl.kebhic.workers.dev/"; E = html.escape
def seance(c):
    m, k = c.split("."); lien = f"seances/s0{k}/index.html" if m == "1" else f"modules/m{m}/s0{k}/index.html"
    t = (S / lien).read_text(encoding="utf-8"); titre = html.unescape(re.sub("<[^>]+>", " ", re.search("<h1.*?</h1>", t, re.S)[0])); d = re.search(r"(\d+) min (\d+) s", t)
    return lien, " ".join(titre.split()), int(d[1]) * 60 + int(d[2])
hm = lambda s: f"{s // 3600} h {s % 3600 // 60:02d}"; mn = lambda s: f"{round(s / 60)} min"
def lie(t, f):  # « séance 11.5 », « 11.2, n° 1 » : liens vers le module 11
    return re.sub(r"(?<![\d.])(11\.[1-5]|1\.8)(?![\d.])", lambda m: f(m[1]), t)
lh = lambda c: f"<a href='../{(f'modules/m11/s0{c[-1]}' if c[:2] == '11' else 'seances/s0' + c[-1])}/index.html'>{c}</a>"
ltx = lambda c: f"[{c}]({BASE}{(f'modules/m11/s0{c[-1]}' if c[:2] == '11' else 'seances/s0' + c[-1])}/index.html)"
h = ["<link rel='stylesheet' href='../assets/plan.css'>", "<article class='plan'><p class='surtitre'>Pour les étudiants et les enseignants</p><h1>Par où commencer ?</h1>",
     "<p class='chapo'>Le site a 76 séances. Personne ne les suit toutes en un semestre. Voici trois plans de quatorze semaines, et une aide pour choisir quand on écrit un mémoire.</p><ul class='choix'>"]
h += [f"<li><a href='#{p['cle']}'><strong>{E(p['titre'])}</strong><span>{E(p['but'])}</span></a></li>" for p in P] + ["<li><a href='#memoire'><strong>J'écris un mémoire</strong><span>Choisir ses séances selon sa question.</span></a></li></ul>",
     "<p class='actions'><a class='bouton second' href='plan_de_cours.pdf' download>Télécharger les plans (PDF)</a></p>", "<h2>Une semaine type</h2><dl class='semaine'>"] + [f"<div><dt>{a}</dt><dd>{E(b)}</dd></div>" for a, b in SEMAINE] + ["</dl>"]
q = ["## Une semaine type {-}\n"] + [f"- **{a}.** {b}" for a, b in SEMAINE] + ["\n**À savoir.**\n"] + [f"- {r}" for r in RESERVES]
for p in P:
    tot = 0; lig = []; md = []
    for i, (c, faire, ev) in enumerate(p["semaines"], 1):
        if c:
            l, t, d = seance(c); tot += d
            lig.append(f"<tr><th scope='row'>{i}</th><td><a href='../{l}'>{c} · {E(t)}</a><small>vidéo {mn(d)}</small></td><td>{E(faire)}</td><td>{lie(E(ev), lh)}</td></tr>")
            md.append(f"| {i} | | [{c}]({BASE}{l}) · {t} ({mn(d)}) | {faire} | {lie(ev, ltx)} |")
        else: lig.append(f"<tr class='bilan'><th scope='row'>{i}</th><td colspan='2'>{E(faire)}</td><td>{lie(E(ev), lh)}</td></tr>"); md.append(f"| {i} | | {faire} | | {lie(ev, ltx)} |")
    assert len(p["semaines"]) == 14
    h.append(f"<section id='{p['cle']}'><h2>{E(p['titre'])}</h2><p><strong>Pour qui ?</strong> {E(p['public'])}</p><p><strong>Avant de commencer.</strong> {E(p['avant'])}</p><p><strong>But.</strong> {E(p['but'])} Vidéos : {hm(tot)} en tout.</p>"
             f"<div class='defile'><table><thead><tr><th>Semaine</th><th>Séance</th><th>L'étudiant apprend à…</th><th>Évaluation</th></tr></thead><tbody>{''.join(lig)}</tbody></table></div>" + (f"<p>{E(VARIANTE)}</p>" if p["cle"] == "decider" else "") + "</section>")
    q.append(f"\n\\newpage\n\n## {p['titre']} {{-}}\n\n**Pour qui ?** {p['public']}\n\n**Avant de commencer.** {p['avant']}\n\n**But.** {p['but']} Vidéos : {hm(tot)} en tout.\n\n| | Date | Séance | L'étudiant apprend à… | Évaluation |\n|:-|:-----|:--------------------|:---------------------|:---------------|\n" + "\n".join(md) + ("\n\n" + VARIANTE if p["cle"] == "decider" else ""))
    print(p["cle"], hm(tot))
h.append("<section id='memoire'><h2>J'écris un mémoire</h2><p>Partez de votre question. Si les réseaux sont nouveaux pour vous, commencez par les séances 0.5, 0.6, 1.1 et 1.7.</p><ul class='memoire'>"); q.append("\n\\newpage\n\n## J'écris un mémoire {-}\n\nPartez de votre question. Si les réseaux sont nouveaux pour vous, commencez par les séances 0.5, 0.6, 1.1 et 1.7.\n")
for n, l in MEMOIRE:
    a = [(c, *seance(c)) for c in l.split()]
    h.append(f"<li><h3>{E(n)}</h3><ul>" + "".join(f"<li><a href='../{x[1]}'>{x[0]} · {E(x[2])}</a></li>" for x in a) + "</ul></li>"); q.append(f"\n**{n}.** " + " ; ".join(f"[{x[0]}]({BASE}{x[1]}) {x[2]}" for x in a) + ("" if a[-1][2][-1] in "?!" else "."))
h += ["</ul></section><section><h2>À savoir</h2><ul>"] + [f"<li>{E(r)}</li>" for r in RESERVES] + ["</ul></section></article>"]
D = S / "plan"; D.mkdir(exist_ok=True); cat = json.loads((ICI.parent / "catalogue.json").read_text(encoding="utf-8"))
(D / "index.html").write_text(page(cat, f"Par où commencer ? · {cat['titre_site']}", "\n".join(h), 1), encoding="utf-8"); (S / "assets" / "plan.css").write_text((ICI / "plan.css").read_text(encoding="utf-8"), encoding="utf-8")
Y = '---\ntitle: "Plans de cours"\nsubtitle: "Deep Learning Visual Academy · trois plans de quatorze semaines"\nauthor: "Hicham Kebieche — Université de Béjaïa"\nlang: fr\nformat:\n  pdf:\n    pdf-engine: lualatex\n    documentclass: scrartcl\n    papersize: a4\n    fontsize: 11pt\n    geometry: margin=2cm\n    colorlinks: true\nheader-includes: |\n  \\renewcommand{\\arraystretch}{1.2}\n---\n\n'
(D / "plan_de_cours.qmd").write_text(Y + "\n".join(q) + "\n", encoding="utf-8")
if "--sans-pdf" not in sys.argv:
    subprocess.run(["pandoc", "plan_de_cours.qmd", "-f", "markdown", "-o", "plan_de_cours.pdf", "--pdf-engine=lualatex", "-V", "documentclass=scrartcl", "-V", "papersize=a4", "-V", "fontsize=11pt", "-V", "geometry:margin=2cm", "-V", "colorlinks=true", "-V", "lang=fr"], cwd=D, check=True)
