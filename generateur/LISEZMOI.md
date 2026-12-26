# Deep Learning Visual Academy — site des films sur Cloudflare

Ce dossier fabrique un site statique pour le parcours de deep learning (premier module en
ligne : le perceptron multicouche, 24 épisodes et 8 séances), puis l'envoie sur Cloudflare
Workers. Le site n'a besoin d'aucun serveur.

Adresse : **https://dl.kebhic.workers.dev** (l'ancienne adresse
`mlp-visual-academy.kebhic.workers.dev` redirige vers celle-ci).

## Pourquoi les vidéos sont découpées

Cloudflare refuse tout fichier de plus de 25 Mio. Un film de 10 minutes en 1080p dépasse
cette taille. `construire.py` découpe donc chaque film en segments de quelques secondes
(format HLS), sans le réencoder : la qualité reste identique et l'opération prend quelques
secondes par film. Le navigateur lit les segments à la suite, comme sur une plateforme vidéo.

Les vidéos de `videos_6s.txt` (décembre 2026) sont en morceaux d'environ 6 secondes ; les suivantes, d'environ 14 secondes,
pour rester loin des 20 000 fichiers permis. Ne pas refaire les anciennes : Git garde tout, et le dépôt doublerait de taille.

## Ce qu'il faut installer une fois

1. **Python 3.9 ou plus récent** (celui de python.org convient).
2. **ffmpeg** : `winget install Gyan.FFmpeg`, puis fermer et rouvrir PowerShell.
3. **Node.js LTS** : `winget install OpenJS.NodeJS.LTS`.
4. **Un compte Cloudflare** (gratuit, sans carte bancaire), avec la double authentification activée.

Pandoc ou Quarto, s'ils sont installés, servent à mettre en forme les dossiers pédagogiques.

## Publier

1. Ouvrir PowerShell dans ce dossier (`D:\mlp_site`).
2. Première fois seulement : `npx wrangler login` (une page Cloudflare s'ouvre ; accepter).
3. Lancer, en indiquant le ou les dossiers où se trouvent les films et documents :

```powershell
.\publier.ps1 -Source "D:\mlp_film"
```

Si PowerShell refuse d'exécuter le script : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Le parcours en modules

L'accueil présente cinq modules, déclarés dans `catalogue.json` (rubrique `modules`) :
0 De l'économétrie au neurone, 1 Le perceptron multicouche, 2 Séquences et attention,
3 Projet, 4 Dire l'incertitude. Un module sans fichier publié apparaît « en préparation ». Titres et résumés se
modifient dans le catalogue ; on peut aussi ajouter un module (identifiant `m5`, etc.).

Les adresses du module 1 ne changent pas (`/seances/s04/`, `/episodes/e05/`) : les liens
déjà partagés restent valables. Les autres modules ont leurs pages sous `/modules/m0/`,
`/modules/m2/`…

## Fichiers reconnus

Le script cherche dans tous les sous-dossiers des `-Source`, quel que soit leur rangement.

**Module 1 (perceptron multicouche)** — noms historiques :

| Contenu | Nom attendu |
| --- | --- |
| Film d'un épisode | `MLP_Visual_Academy_E05_<nom>.mp4` et `..._sans_sous_titres.mp4` |
| Sous-titres, narration | `MLP_Visual_Academy_E05_<nom>.srt`, `..._narration.md` |
| Dossier pédagogique | `E05_dossier_pedagogique.md` |
| Vidéo d'une séance | `MLP_V2_S04_<nom>.mp4` (et `..._sans_sous_titres.mp4`, `.srt`, `_narration.md`) |
| Documents d'une séance | `seance04_cours.pdf`, `_exercices`, `_tp`, `_synthese`, `_projet` |
| Programmes et données | fichiers `.R`, `.py`, `.csv` rangés directement dans un dossier `seance04` |
| Archive des sources | `MLP_V2_S04_documents.zip` |

**Autres modules** — une seule règle : le nom commence par `DLVA_M<module>_S<séance>_`.
Exemple pour la séance 1 du module 0 :

| Contenu | Nom attendu |
| --- | --- |
| Vidéo | `DLVA_M0_S01_<nom>.mp4` et `..._sans_sous_titres.mp4` |
| Sous-titres, narration | `DLVA_M0_S01_<nom>.srt`, `..._narration.md` |
| Documents | `DLVA_M0_S01_cours.pdf`, `_exercices.pdf`, `_tp.pdf`, `_synthese.pdf`, `_projet.pdf` |
| Programmes et données | fichiers `.R`, `.py`, `.csv` rangés directement dans un dossier `DLVA_M0_S01` |
| Archive des sources | `DLVA_M0_S01_documents.zip` |

Pour donner un titre aux séances d'un module, ajouter dans son entrée du catalogue :
`"nb_seances": 6, "seances": {"1": {"titre": "..."}, "2": {"titre": "..."}}`.
Sans cela, la séance s'appelle « Séance 1 ».

Quand le film sans sous-titres et le `.srt` existent, le site utilise la version propre et
affiche des sous-titres que l'étudiant peut masquer. Sinon il utilise le film sous-titré.
Si un même fichier existe en plusieurs exemplaires, le plus récent est retenu.

## Modifier les textes

Tout est dans `catalogue.json` :

- `titre_site`, `accroche`, `presentation`, `parcours` : textes de l'accueil ;
- `modules` : le parcours ;
- `episodes` : titres des 24 épisodes ;
- `seances` : titres des 8 séances du module MLP ; `episodes_lies` donne les épisodes à revoir ;
- `avertissements` : encadré affiché sous le titre d'une page. Il signale aujourd'hui les
  données simulées de l'épisode 23, de l'épisode 24 et de la séance 8. Clés : `e23`, `s08`,
  `m0-s01`… Quand la séance 8 passera sur des données réelles, supprimer ou réécrire `s08`.

## Mettre à jour

Relancer `.\publier.ps1`. Un film déjà découpé n'est pas refait s'il n'a pas changé.
Pour vérifier le site avant l'envoi : `python -m http.server 8000 -d site`, puis ouvrir
http://localhost:8000.

Une page dont tous les fichiers ont été retirés reste dans `site/` : supprimer le dossier
`site` avant de reconstruire pour repartir de zéro (les films sont alors redécoupés).

## Limites vérifiées par le script

25 Mio par fichier et 20 000 éléments par version du site. Le script s'arrête avec un
message si l'une est dépassée ; un fichier de séance trop gros (une archive, par exemple)
est simplement laissé de côté, avec un avertissement.

## Contenu de ce dossier

- `construire.py` : fabrique le site dans `site/`.
- `catalogue.json` : textes, modules, titres, avertissements.
- `gabarit/` : feuille de style, lecteur, icône, en-têtes HTTP, hls.js (licence Apache 2.0).
- `wrangler.jsonc` : configuration Cloudflare (nom `dl`).
- `publier.ps1` : construction et envoi en une commande.

## Plans de cours (`/plan/`)

`plan/plan.py` contient les trois plans et l'aide pour les mémoires ; `python plan/construire_plan.py ../site` fabrique la page, le PDF et sa source, à partir des titres et des durées des pages déjà construites. À lancer après `construire.py`. Le bouton de l'accueil vient de `construire.py`.

## Séances en anglais (`/en/`)

`en/seances_en.json` décrit les séances traduites ; `python en/construire_en.py ../site livraison` fabrique les pages. Le lien de la page française vient de la clé « en » de la séance, dans `catalogue.json`.

L’accueil anglais (`/en/`) est fait par le même programme, à partir de `en/accueil_en.json`.
