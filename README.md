# Prediction de l'attrition des clients d'un commerce en ligne

Etapes A et B : extraction verifiee, conversion UCI vers Parquet, Bronze/Silver Delta,
qualite des donnees, exploration et snapshots clients avec labels d'inactivite a 90 jours.
Aucun modele n'est encore entraine.

## Installation

Prerequis : Python >= 3.12, Docker Desktop, 4 CPU et 6 Go disponibles pour le conteneur.
Spark utilise Python 3.12 et Java 17 dans Docker, exclusivement.
Les versions sont fixees dans requirements.txt, requirements-dev.txt et requirements-notebook.txt.
Depuis la racine du depot, sous PowerShell :

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m retail_churn.poc --stage download
.venv\Scripts\python.exe -m retail_churn.poc --stage convert
docker.exe build -f Dockerfile.spark -t mlops-retail-churn:spark-poc .
```

Le ZIP valide est reutilise sans HTTP. Un checksum incorrect declenche une erreur.
Pour le fichier deja present lors de la premiere execution, downloaded_at:null indique
que la date du telechargement initial est inconnue ; verified_at donne la date de verification.
Les donnees et les tables Delta restent dans data/, hors Git. Leur versionnage DVC viendra ensuite.

## Preuve de concept et Data Engineering

```powershell
docker.exe run --rm --cpus=4 --memory=6g --mount "type=bind,source=${PWD}/data,target=/app/data,readonly" --mount "type=bind,source=${PWD}/reports,target=/app/reports" mlops-retail-churn:spark-poc --stage spark
docker.exe run --rm --cpus=4 --memory=6g --entrypoint python --mount "type=bind,source=${PWD}/data,target=/app/data" --mount "type=bind,source=${PWD}/reports,target=/app/reports" mlops-retail-churn:spark-poc -m retail_churn.data_engineering
.venv\Scripts\python.exe tools/execute_notebook.py
```

Le pipeline B remplace ses tables a chaque execution (Bronze, Silver achats/retours et snapshots).
Les chemins, seuils, coupures et horizon sont dans configs/pipeline.yaml, embarque dans l'image.
Reconstruire l'image apres une modification de code ou configuration.
Le premier demarrage Spark demande un acces Maven pour les JAR Delta.
Ne pas lancer plusieurs pipelines Spark simultanement sur une machine de 16 Go.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest tests/unit -q
.venv\Scripts\python.exe -m ruff check .
docker.exe run --rm --cpus=4 --memory=6g --entrypoint sh --mount "type=bind,source=${PWD}/tests,target=/app/tests,readonly" mlops-retail-churn:spark-poc -c "pip install -q pytest==9.2.0 && python -m pytest tests -q -p no:cacheprovider"
```

Les tests Spark utilisent uniquement de petits jeux construits a la main. Ils verifient chaque
regle de nettoyage, les features, les fenetres temporelles, les labels et l'absence de fuite :
ajouter des transactions futures ne doit changer aucune feature ni ajouter de client au passe.

## Resultats et definitions

- reports/poc.md : preuve de concept et chiffres du fichier complet.
- reports/data_quality.md : retraits par regle, clients/observations et churn par jeu.
- reports/*_metrics.json : mesures machine de temps, memoire et volumes.
- notebooks/01_exploration.ipynb : six figures executees, legendes en francais.
- docs/decisions.md : nettoyage, features, cible et separation temporelle.

Les annulations sont comptees en lignes, pas en factures distinctes. Les clients sont comptes
par identifiant non manquant. Les observations sont des couples client/coupure : un meme client
peut appartenir a plusieurs jeux. La population exige un achat dans les 365 jours precedents (active_window_days).
Le churn signifie aucun achat dans les 90 jours suivants.
Les pics memoire sont les sommes de RSS Python/JVM observees toutes les 50 ms ; la construction
Docker est exclue. Les details et limites sont dans les rapports.

Source : Chen, D. (2012), Online Retail II [Dataset], UCI Machine Learning Repository,
https://doi.org/10.24432/C5CG6D, licence CC BY 4.0.
