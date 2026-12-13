# Script de demonstration (3 minutes)

Preparation (avant la presentation) : Docker Desktop demarre,
`docker compose --profile serving --profile monitoring up -d --wait`, `tools/drift_report.py`
deja execute, onglets ouverts : MLflow (:5000), API `/docs` (:8000), Grafana (:3000),
rapport `reports/drift/reel_train_vers_validation.html`, page GitHub Actions.

| Temps | Action | Ce qu'on montre |
|---|---|---|
| 0:00 | `python -m dvc status` | « Data and pipelines are up to date. » : pipeline reproductible, rien a recalculer |
| 0:15 | MLflow : experience `retail-churn`, Registry `retail-churn-api` | 7 runs compares, alias `champion` (v1) et `challenger` (v2) |
| 0:40 | API `/docs` : `POST /predict` avec `docs/examples/predict.json` | probabilite, classe, nom et version du modele |
| 0:55 | meme appel avec `recency_days = -1` | erreur 422 claire, aucune valeur journalisee |
| 1:05 | lancer `python tools/load_test.py --scale 0.25`, ouvrir Grafana | trafic, latence p95, 4xx/5xx, predictions par classe, CPU et memoire |
| 1:45 | rapport Evidently de la derive reelle | 11 features derivees sur 19, alerte ; PR-AUC du champion stable (0,846) |
| 2:15 | `python tools/rollback.py --to 2` puis `/model-info` | version 2 servie (challenger) |
| 2:30 | `python tools/rollback.py --rollback` puis `/model-info` | retour a la version 1 en quelques secondes |
| 2:45 | GitHub Actions | derniere CI et CD reussies |

Si une etape echoue en direct : les captures reelles sont dans `reports/screenshots/`.
