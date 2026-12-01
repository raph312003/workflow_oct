1) python3 -m extract_dataset_to_csv -> Lancer le script extract_dataset_to_csv pour créer le fichier csv avec les liens de téléchargments

2) python3 -m scripts.manifest -> Lancer le scripts mamifest qui permet de split les données en train, val, test sans faire du data leakage

3) python3 scripts.dataset_label -> Pour l'entraînement de RetFound/UdMIL utiliser ce script pour fusionner les labels avec chaque images.


