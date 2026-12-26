# Vidéothèque (`/videotheque/` et `/videotheque/en/`)

- `contenu.py` : textes des sujets, en français et en anglais, et liste des sept salles.
- `chapitres.json` : chapitres et transcriptions, tirés des programmes des vidéos.
- `construire_videotheque.py` : fabrique les pages (`python construire_videotheque.py`, Pandoc nécessaire).
- `videotheque.css`, `videotheque.js` : style, lecteur, recherche.

Les vidéos sont dans `site/media/v<numéro>/` : `l-fr`, `l-en` (longues), `s-fr`, `s-en` (courtes), en segments
de 30 secondes pour économiser le nombre de fichiers (limite Cloudflare : 20 000).
Pour passer une vidéo sur YouTube : ajouter `yt={"l-fr": "identifiant"}` au sujet dans `contenu.py`, puis reconstruire.

Ce programme n'écrit que dans `site/videotheque` et `site/assets/videotheque.*`. `../construire.py` n'y touche pas.
