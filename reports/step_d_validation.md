# Validation locale de l'etape D - 13 decembre 2026

Les verifications locales ci-dessous ont precede le commit D. La validation
distante est maintenant terminee ; ses resultats et liens figurent dans la derniere section.

| Controle | Resultat mesure |
|---|---|
| Ruff | Reussi |
| Suite complete Docker, Python 3.12 | 89 tests reussis, aucune erreur |
| Couverture retail_churn | 85.01 %, seuil conserve a 70 % |
| Controleurs, verification complementaire | 4 tests reussis, dont une nouvelle regression CI sans .env |
| Echantillon CI | 10000 lignes exclusivement synthetiques |
| Parite Spark / export CI | Erreur maximale 0.0, classes identiques |
| Registry CI | PostgreSQL + MinIO isoles, chargement par alias champion |
| API HTTP CI | /health, /model-info, /predict reussis ; entree invalide refusee avec 422 |
| Recu du vrai holdout | SHA256 inchange |

La couverture est passee de 51,49 % a 85.01 % en testant les vrais
controleurs de preparation, d'entrainement et de publication sur des donnees
temporaires synthetiques. Aucun module n'est masque et le seuil n'a pas ete baisse.
La verification complementaire des controleurs a ete ajoutee apres la construction
de l'image de la suite complete ; elle a ete executee separement.

Les tests verifient la reconciliation des rejets, la regeneration identique des
snapshots, la population de validation commune, la selection sur validation,
la consultation unique du test synthetique et la publication idempotente.
Les modeles et le holdout reels n'ont ete ni reentraines ni reevalues.

Les avertissements observes concernent les dependances (depreciations et schema
MLflow), un segment synthetique sans positifs et le logger Py4J a la fermeture.
Ils n'ont provoque ni echec de test ni echec du seuil.

Les preuves detaillees locales sont `reports/ci/coverage.json`, `coverage.xml`,
`step_d_pytest.xml`, `ci_parity_metrics.json`, `ci_smoke_metrics.json` et
`local_ci_metrics.json`. GitHub archivera ces preuves lors d'une execution distante.
Les images ont ete reutilisees apres reconstruction de l'image de test ; les
images de base et API etaient deja construites et leurs sources inchangees.

`tools/prepare_serving.py` fournit la preparation reproductible du vrai champion
sans nouveau fit. Le profil serving est arrete avant Spark, y compris dans le
runner DVC. `dvc status` signale des dependances modifiees (runner/Compose) ;
aucun `dvc repro` n'a ete lance pour les masquer.

## Livraison continue temporaire : verification complementaire

La cible temporaire GitHub a ete choisie. Le workflow publie l'API sur GHCR
apres une CI reussie sur un push de main du meme depot, puis le job de test
telecharge le digest publie et la fixture de cette execution CI precise.
Il verifie le service et arrete les conteneurs a la fin du job.

Verification locale complementaire : **55 tests unitaires reussis** dans
l'image Docker reconstruite, dont neuf tests de controleurs. Les regressions
ont ete executees avant implementation (commande absente), puis corrigees.
Les deux workflows passent actionlint 1.7.11 ; Ruff et git diff --check passent.
Le code retail_churn mesure a 85,01 % n'a pas change pendant cet ajout CD.
La suite complete de 89 tests et ces 55 tests unitaires se chevauchent :
ces nombres ne doivent pas etre additionnes.

Le test local de deploiement a restaure l'archive dans un dossier temporaire
vide, tire une image depuis un registre Docker localhost par digest et compare
son identifiant a celui du conteneur. La publication synthetique MLflow et les
appels HTTP ont reussi ; le refus 422 a ete verifie. Le controleur a nettoye
ses services, puis le registre localhost temporaire a ete arrete.
Les preuves locales sont `reports/ci/cd_deployment_metrics.json` et
`reports/ci/cd_smoke_metrics.json`. Aucun test, entrainement ou modele reel
n'a ete utilise pour ce deploiement. Le recu du vrai test reste identique.

## Validation distante GitHub Actions : terminee

Commit de code verifie : `859f1ca84e9950b106d13ed3f93037e9064ffe77`.

- [CI reussie](https://github.com/jagp1504/repo-mlops-retail-churn/actions/runs/49128949783) : **95 tests reussis**,
  aucune erreur, aucun echec et aucun test ignore ; couverture **85.01 %**
  sur 1 041 instructions, seuil conserve a 70 %, aucune ligne exclue.
- La CI a verifie 10 000 observations synthetiques, une parite exacte des
  probabilites et classes, le Registry PostgreSQL/MinIO isole et le smoke HTTP.
- [CD reussie](https://github.com/jagp1504/repo-mlops-retail-churn/actions/runs/49129878345) : image publiee sur GHCR, tiree par digest,
  fixture de cette CI restauree, publication MLflow et smoke HTTP reussis.
  Le conteneur utilise exactement l'identifiant de l'image telechargee.
  Le refus 422 et le nettoyage automatique ont ete executes avec succes.

Image publiee : `ghcr.io/jagp1504/repo-mlops-retail-churn@sha256:fbc6d55093f9e5785278f41c5e9322276f4c370711df25a588c58e511828a9b7`.

Les artefacts `preuves-ci`, `fixture-serving-ci` et `preuves-cd` sont rattaches
aux executions ci-dessus. La synthese machine est dans
`reports/step_d_remote_metrics.json`. Captures reelles :
`reports/screenshots/github_ci_step_d.png` et `github_cd_step_d.png`.
Le recu du vrai test conserve son SHA256 ; aucun reentrainement ou nouveau
scoring du vrai holdout n'a ete effectue.

## Limites et suite

L'environnement de test GitHub est temporaire et s'arrete a la fin du job :
il ne constitue pas une URL publique permanente. L'API locale du vrai champion
reste disponible. Les changements de dependances DVC documentes plus haut
n'ont pas ete masques par une reproduction.
L'etape D est validee. Les etapes E, F et G attendent une revue et une nouvelle
instruction de l'utilisateur.
Les annotations Actions signalent la depreciation du runtime Node 20 de
certains tags d'actions ; GitHub les a executes avec Node 24. Les jobs ont
reussi. Une mise a jour des tags pourra etre traitee lors de la maintenance.
