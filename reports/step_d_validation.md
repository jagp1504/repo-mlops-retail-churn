# Validation locale de l'etape D - 13 decembre 2026

Le pipeline CI local a reussi. Cette verification ne constitue pas une execution
GitHub Actions : les modifications D ne sont ni commitees ni poussees.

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

## Limites et prochaine validation

Le workflow CD est pret pour la cible temporaire choisie. Aucune image n'a
encore ete publiee sur GHCR et aucune execution GitHub Actions n'a eu lieu.
Ces verifications distantes requierent l'autorisation de commit/push des
changements D. Leur resultat et leurs URL devront etre notes apres execution.
La cible temporaire n'offre pas d'URL publique permanente.
Les etapes E, F et G restent hors du perimetre de cette session.
