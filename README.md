# Prediction de l'attrition des clients d'un commerce en ligne

Etapes A, B et C : extraction verifiee, conversion UCI vers Parquet, Bronze/Silver Delta,
qualite des donnees, exploration et snapshots clients avec labels d'inactivite a 90 jours.
Les modeles MLlib et leur selection sont decrits dans reports/model_comparison.md.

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
.venv\Scripts\python.exe -m pytest tests/unit/test_ingestion.py tests/unit/test_support.py -q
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


## Modelisation, MLflow et DVC

Installer DVC et construire les images depuis la racine (les builds sont effectues avant Spark) :

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dvc.txt
.venv\Scripts\python.exe tools/create_env.py
docker.exe build -f Dockerfile.spark -t mlops-retail-churn:spark-poc .
docker.exe build -f Dockerfile.training -t mlops-retail-churn:training .
docker.exe build -f Dockerfile.minio -t mlops-retail-churn:minio .
.venv\Scripts\python.exe -m dvc repro
.venv\Scripts\python.exe tools/report_training.py
```

Les trois services de suivi sont arretes avant Spark, puis demarres pour publier les
resultats. Les volumes PostgreSQL/MinIO sont persistants. Ne pas lancer le stack et
un autre job Spark manuellement en parallele. La premiere construction MinIO depuis
la source officielle est plus longue ; la revision et le checksum sont fixes.

Les ports libres choisis sont dans .env : MLFLOW_PORT pour l'interface, MINIO_PORT
pour S3, MINIO_CONSOLE_PORT pour la console. Ouvrir MLflow sur localhost avec le port
MLFLOW_PORT (5000 par defaut). Les secrets ne sont jamais affiches par le generateur.

Les donnees sont suivies dans dvc.lock, hors Git. Sans cache, dvc repro reconstruit
les etapes depuis le ZIP UCI public. Avec les memes entrees, le cache et le recu de
test preservent les metriques sans nouvelle consultation du holdout. Un nouveau
protocole d'experience doit etre explicite, pas obtenu en effacant le recu de test.

L'etape `train` compare l'identite de l'experience figee
(`data/models/receipt_identity.json`) avant tout conteneur Spark : code d'entrainement,
snapshots, archive source et configuration `training`. Si rien n'a change, elle
reutilise l'experience sans ajustement ni scoring du test ; un changement de l'API ou
du monitoring ne relance donc plus l'entrainement. Si une entree d'entrainement change,
l'etape echoue en nommant l'element modifie. Apres la premiere reproduction,
`dvc status` doit afficher « Data and pipelines are up to date. ».

Rapports : reports/model_comparison.md, reports/error_analysis.md et
reports/model_comparison_metrics.json. Les figures PR, matrices de confusion et
importances sont dans reports/model_artifacts/ ; les modeles restent dans data/models/
et dans MinIO. Le Registry expose models:/retail-churn@champion.

Tests de modelisation dans Docker :

```powershell
docker.exe run --rm --cpus=4 --memory=6g --entrypoint sh --mount "type=bind,source=${PWD}/tests,target=/app/tests,readonly" mlops-retail-churn:training -c "pip install -q pytest==9.2.0 && python -m pytest tests -q -p no:cacheprovider"
```

Les tests incluent les metriques calculees a la main, les poids de classes, les trois
classifieurs, le baseline, le scaler appris sur train, le save/load MLflow et le recu
qui interdit une seconde evaluation du test. La capture de l'interface MLflow reelle
est dans reports/screenshots/ ; elle peut etre regeneree avec tools/capture_mlflow.py
(Playwright et Chrome installes).

Le notebook notebooks/02_experimentation.ipynb explique en francais les resultats
figes, sans recalculer de predictions. tools/verify_tracking.py controle les runs,
les metriques et l'alias depuis l'API. tools/verify_model_artifacts.py s'execute dans
l'image de modelisation avec MLFLOW_TRACKING_URI et les dossiers data/reports montes :
il compare tous les fichiers du champion sans demarrer Spark.


## API legere et verification CI (etape D)

L'API charge `models:/retail-churn-api@champion` depuis le Registry MLflow.
Elle utilise un export Python de la foret choisie, sans Java ni Spark au service.
Le modele d'origine `retail-churn` reste conserve. Aucune nouvelle selection,
aucun reentrainement ni nouvelle evaluation du vrai test n'est effectue par l'export.

Apres les constructions precedentes et la publication du champion :

```powershell
docker.exe build -f Dockerfile -t mlops-retail-churn:api .
.venv\Scripts\python.exe tools/prepare_serving.py
docker.exe compose --profile serving up -d api
.venv\Scripts\python.exe tools/smoke_api.py
```

`prepare_serving.py` telecharge le champion, arrete le suivi et l'API avant
la comparaison Spark sur 512 observations de validation, puis publie l'export.
La promotion exige une erreur maximale <= 1e-12 et des classes identiques.
L'export peut etre reutilise ; le Registry d'entrainement et son alias sont preserves.
Les preuves sont dans `reports/serving_parity_metrics.json` et
`reports/serving_registry_metrics.json`.
Cette preparation est aussi l'etape DVC `export_serving` : `dvc repro` va donc
de l'archive brute jusqu'au modele servi `retail-churn-api@champion` en une commande.

L'API ecoute sur localhost:8000 : `GET /health/live`, `GET /health/ready`
(`GET /health` = disponibilite), `GET /model-info` et `POST /predict`.
Le corps exemple est `docs/examples/predict.json`.
Les 19 features sont obligatoires ; les valeurs negatives, non finies,
types incorrects et fenetres non cumulatives sont refuses (422). Un client hors de la
population active (aucun achat dans les 365 jours, ou dernier achat avant le premier)
est aussi refuse (422), comme a l'entrainement.
Un modele indisponible produit 503 ; les erreurs ne revelent pas de secrets.

Le modele est charge en arriere-plan : `/health/live` repond des le demarrage, meme si
le Registry est arrete, et `/health/ready` reste a 503 jusqu'au chargement. En cas de
panne du Registry, l'API reessaie seule (1, 2, 4... jusqu'a 30 s) et devient disponible
sans redemarrage ; chaque echec est journalise avec son type d'erreur uniquement.

```powershell
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType application/json -InFile docs/examples/predict.json
.venv\Scripts\python.exe tools/ci_pipeline.py
```

La CI construit les images sequentiellement, execute Ruff et tous les tests
avec un seuil de couverture de 70 %, puis ajuste une petite foret sur 10 000
lignes synthetiques, verifie l'export et l'enregistre dans un Registry isole
PostgreSQL/MinIO. Un vrai appel HTTP valide ensuite l'API.
Les tests utilisent des dossiers temporaires ; seuls `data/ci` et `reports/ci`
sont montes dans les conteneurs CI, jamais les donnees ou modeles du projet.
Les services CI sont supprimes en fin d'execution, sans toucher aux volumes
persistants du suivi principal. Les preuves locales restent dans `reports/ci`.
`--skip-build` est reserve aux images reconstruites depuis les fichiers courants.
Le workflow GitHub publie les rapports comme artefacts, meme en cas d'echec.
Une execution locale ne constitue pas une preuve d'execution GitHub Actions.


## Livraison continue : environnement de test temporaire

Apres une CI reussie sur un push de `main`, le workflow CD construit l'API et
la publie sur GHCR, avec un tag lie au commit et `latest`. Un second job Ubuntu
recupere uniquement l'artefact synthetique de cette execution CI et telecharge
l'image publiee **par digest SHA256**. Il ne reconstruit pas l'API et n'entraine
aucun modele. Il enregistre le pyfunc synthetique dans PostgreSQL/MinIO/MLflow
temporaires, puis verifie `/health`, `/model-info`, `/predict` et le refus 422.
L'identifiant de l'image utilisee par le conteneur doit correspondre a celui
de l'image telechargee. Les resultats sont conserves dans l'artefact `preuves-cd`.

La fixture passe dans une archive ZIP aux chemins stables ; elle contient
uniquement l'export synthetique, sa provenance, sa preuve de parite et un exemple
de requete. Les donnees et le champion reels ne sont pas transmis a GitHub.
Le jeton automatique `GITHUB_TOKEN` dispose seulement des droits utiles a chaque
job. Aucun serveur SSH, secret de serveur ou runner personnel n'est requis.

Ce deploiement est un environnement de verification temporaire : le service
est arrete a la fin du job, meme en cas d'echec. Il ne fournit pas d'URL publique
permanente. L'API locale reste disponible pour la demonstration interactive.
Le maintien d'un service public et du monitoring releve d'une decision ulterieure.

La validation locale reproduit telechargement par digest, restauration de
l'archive dans un dossier vide et smoke HTTP avec un registre Docker temporaire
sur localhost. Elle ne prouve pas une publication GHCR ou une execution Actions.
Voir `reports/step_d_validation.md` pour les resultats effectivement observes.

Validation distante de l'etape D : [CI reussie](https://github.com/jagp1504/repo-mlops-retail-churn/actions/runs/49128949783)
(95 tests, 85.01 % de couverture) et
[CD temporaire reussie](https://github.com/jagp1504/repo-mlops-retail-churn/actions/runs/49129878345).
Les captures et le digest publie sont references dans `reports/step_d_validation.md`.
