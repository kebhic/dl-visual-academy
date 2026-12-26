# Vidéothèque (`/videotheque/` et `/videotheque/en/`)

- `contenu.py` : textes des sujets, en français et en anglais, et liste des sept salles.
- `chapitres.json` : chapitres et transcriptions, tirés des programmes des vidéos.
- `construire_videotheque.py` : fabrique les pages (`python construire_videotheque.py`, Pandoc nécessaire).
- `videotheque.css`, `videotheque.js` : style, lecteur, recherche.

Les vidéos sont dans `site/media/v<numéro>/` : `l-fr`, `l-en` (longues), `s-fr`, `s-en` (courtes), en segments
de 30 secondes pour économiser le nombre de fichiers (limite Cloudflare : 20 000).
Quand une vidéo longue n’est pas dans `site/media`, la page annonce « bientôt sur YouTube » et propose la version courte.
Pour afficher une vidéo YouTube : ajouter `yt={"l-fr": "identifiant"}` au sujet dans `contenu.py`, puis reconstruire.

Ce programme n'écrit que dans `site/videotheque` et `site/assets/videotheque.*`. Le menu « Vidéothèque » et la rubrique de l’accueil viennent de `../construire.py` (`bandeau_videotheque`) : les garder lors des mises à jour du cours.

Encadrés « À voir en vidéo » : `encadres.py` les fabrique d'après les liens `s=[...]` de `contenu.py`. `../construire.py` les ajoute aux séances et aux épisodes. Après un changement de liens sans reconstruire le cours : `python encadres.py`.
