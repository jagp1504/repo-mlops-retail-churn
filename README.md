# Prediction de l'attrition des clients d'un commerce en ligne

Etape A uniquement : extraction verifiee, conversion des deux feuilles UCI en Parquet,
preuve de concept Spark/Delta. Aucun nettoyage ni apprentissage a ce stade.

Prerequis : Python >= 3.12, Java 17, environ 4 Go disponibles pour Spark.
Les versions de reference sont dans `requirements.txt` et `requirements-dev.txt`.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m retail_churn.poc --stage download
.venv\Scripts\python.exe -m retail_churn.poc --stage convert
.venv\Scripts\python.exe -m retail_churn.poc --stage spark
```

Resultats et mesures : `reports/poc.md`. Les donnees restent hors Git.
Pour un fichier deja present, `downloaded_at: null` signifie que la date du
telechargement initial est inconnue ; `verified_at` indique la verification actuelle.
Les annulations sont les **lignes** dont Invoice commence par C (pas le nombre de factures).
Clients distincts : identifiants non manquants, y compris les lignes d'annulation.
Les versions de Spark et Delta sont fixees ; leur premier demarrage telecharge les JAR Maven.
Si Windows bloque Hadoop/winutils, utiliser Docker plutot que modifier Hadoop localement.


## Verification Spark sous Docker (solution validee)

Docker Desktop doit etre demarre. Depuis la racine du depot :

```powershell
docker.exe build -f Dockerfile.spark -t mlops-retail-churn:spark-poc .
docker.exe run --rm --cpus=4 --memory=6g --mount "type=bind,source=${PWD}/data,target=/app/data,readonly" --mount "type=bind,source=${PWD}/reports,target=/app/reports" mlops-retail-churn:spark-poc --stage spark
```

Le conteneur utilise Python 3.12, Java 17, Spark `local[4]` et un driver 4g.
Le premier demarrage demande un acces Maven pour Delta. Les donnees restent en lecture seule.
L'image n'inclut ni donnees ni venv. Le probe Windows a rencontre un probleme Ivy/Maven
avant le demarrage de Spark ; le chemin Docker evite de modifier cette installation.
La mesure RSS inclut Python et ses descendants (JVM), par echantillonnage toutes les 50 ms.
La construction de l'image n'entre pas dans le temps du count.
