"""Réponses du modèle choisi à la séance 5.4 pour les 300 phrases étiquetées -> predictions_5_4.csv.   python predire_5_4.py DOSSIER_5.4
Test (numéros 1 à 100) : modèle appris sur 101 à 300. Apprentissage : prédictions non données."""
import csv, os, sys
if __name__ == "__main__":
    d = os.path.abspath(sys.argv[1]); ici = os.getcwd(); sys.path.insert(0, d); os.chdir(d); import tp_m5s04 as T; p = T.predire(T.modele("ensemble"), T.TEST); os.chdir(ici)
    with open("predictions_5_4.csv", "w", newline="", encoding="utf-8") as f: e = csv.writer(f, lineterminator="\n"); e.writerow(["numero", "prediction"]); e.writerows([k + 1, q] for k, q in enumerate(p))
