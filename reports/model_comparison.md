# Modelisation et suivi MLflow - Etape C

## Protocole

Trois familles MLlib (regression logistique, Random Forest, Gradient Boosted Trees) et un baseline fixe.
Deux configurations par famille apprise ; tous les ajustements utilisent uniquement le train.
Selection de la configuration et de la famille par PR-AUC de validation. Le modele retenu n'est pas reajuste sur validation.
Les poids de classes et le scaler LR sont estimes sur train uniquement. Graines fixees a 42.
Train : 34223 observations ; validation : 8643.
Les scores portent sur exactement les memes observations de validation, controlees par empreinte :
`5932f196fe6ace6e553961978f353d7a3442ae7714ce9a28ab8c57de8cf3f763`.
PR-AUC = aire trapezoidale de la courbe precision-rappel exacte, pas accuracy ni average precision.
Les metriques ne sont pas ponderees. Classes : 1 = aucun achat a 90 jours ; 0 = nouvel achat.
Seuils fixes : probabilite > 0,5 (egalite vers classe 0) pour les modeles appris ; recency_days > 90 pour le baseline.
Le baseline utilise recency_days comme score de classement pour PR/ROC (ce score n'est pas une probabilite).

## Comparaison des quatre modeles sur validation

| Modele | Configuration retenue | PR-AUC | ROC-AUC | Precision | Rappel | F1 |
|---|---|---:|---:|---:|---:|---:|
| baseline | {} | 0.805942 | 0.742007 | 0.785699 | 0.699388 | 0.740035 |
| lr | {"maxIter": 60, "regParam": 0.1} | 0.832451 | 0.786965 | 0.789994 | 0.785303 | 0.787642 |
| rf | {"maxDepth": 6, "numTrees": 30} | 0.845624 | 0.797284 | 0.776667 | 0.836333 | 0.805397 |
| gbt | {"maxDepth": 3, "maxIter": 25} | 0.819910 | 0.779448 | 0.757654 | 0.867879 | 0.809030 |

Matrice baseline (lignes = classe reelle 0/1, colonnes = prediction 0/1) : [[2226, 1028], [1620, 3769]].
Matrice lr (lignes = classe reelle 0/1, colonnes = prediction 0/1) : [[2129, 1125], [1157, 4232]].
Matrice rf (lignes = classe reelle 0/1, colonnes = prediction 0/1) : [[1958, 1296], [882, 4507]].
Matrice gbt (lignes = classe reelle 0/1, colonnes = prediction 0/1) : [[1758, 1496], [712, 4677]].

## Recherche d'hyperparametres

| Candidat | Parametres | PR-AUC validation |
|---|---|---:|
| baseline_0 | {} | 0.805942 |
| lr_0 | {"maxIter": 60, "regParam": 0.01} | 0.831880 |
| lr_1 | {"maxIter": 60, "regParam": 0.1} | 0.832451 |
| rf_0 | {"maxDepth": 4, "numTrees": 30} | 0.837838 |
| rf_1 | {"maxDepth": 6, "numTrees": 30} | 0.845624 |
| gbt_0 | {"maxDepth": 3, "maxIter": 25} | 0.819910 |
| gbt_1 | {"maxDepth": 5, "maxIter": 25} | 0.816254 |

## Modele retenu et test final

Modele retenu : **rf_1**, car sa PR-AUC de validation est la plus elevee (0.845624).
Le choix et ses parametres ont ete figes sur disque avant toute prediction ou analyse des labels de test.
Seul ce modele est evalue sur test ; aucun tableau comparatif des concurrents sur test n'est produit.
Un recu persistant interdit une nouvelle evaluation et reutilise les resultats figes lors d'une relance identique.

| Jeu | Observations | PR-AUC | ROC-AUC | Precision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Test du modele retenu | 4324 | 0.737818 | 0.766732 | 0.653671 | 0.852887 | 0.740107 |

Matrice de confusion test : [[1156, 986], [321, 1861]].
La PR-AUC diminue de 0,845624 en validation a 0,737818 sur test ; la ROC-AUC de 0,797284 a 0,766732.
La prevalence du churn passe de 62,35 % a 50,46 %, ce qui influence la precision et la PR-AUC,
mais ne suffit pas a expliquer la baisse de ROC-AUC. Il existe un ecart temporel de generalisation.
Aucun hyperparametre ni seuil n'est modifie apres cette observation.

## Tracabilite et artefacts

Commit de base : `51d03075182f25ebedb9c731b6fde808567fe7d8`.
Code d'entrainement non encore commite : git_dirty=True ; empreinte source `e21b6b38eb9f2325617b10d7c13796381cb54d2c668d454aa029f42115d6ebc2`.
Version DVC des snapshots : `e0cda7d789e930dfb6f34890a1b29105.dir`.
Empreinte SHA256 des snapshots : `62df3ca9c47186611fbc21dd21ee769f33dec9acfe88e77e47f35cb5b200ceb1`.
MLflow conserve chaque configuration, ses metriques, matrices de confusion, courbes PR et importances.
Pour LR, l'importance est la valeur absolue normalisee des coefficients sur variables standardisees.
Pour RF/GBT, c'est l'importance native des arbres. Ces importances de familles differentes ne sont pas directement comparables.
Les donnees, modeles et predictions individuelles restent hors Git ; les rapports contiennent uniquement des agregats.
Le Model Registry utilise l'alias champion ; le modele est telecharge pour verifier l'integrite d'un artefact distant.

## Limites

Le meme client peut apparaitre a plusieurs coupures : les observations ne sont pas independantes.
Les premieres coupures n'offrent que trois mois d'historique ; la tenure observee est censuree a gauche.
Le filtre actif de 365 jours ne signifie pas que tous les clients achetent regulierement.
La petite grille privilegie la faisabilite sur 16 Go ; les seuils et hyperparametres ne sont pas optimises sur test.
Les analyses de segments sont descriptives et ne justifient aucune nouvelle selection a partir du test.
Les temps et pics RSS observes sont dans training_metrics.json et fit_*_metrics.json.

## Verification finale

Sept fits en 147,204 s ; pic RSS de l'arbre de processus observe : 2106,8 Mio.
Les 32 tests Spark de preparation, 6 tests Spark de modelisation et 22 tests unitaires
ont ete verifies dans leurs suites respectives. Ruff et pip check sont propres.
La relance de dvc repro reutilise les cinq etapes ; le recu de test reste identique.
L'audit distant confirme sept runs termines, un seul run avec metriques de test,
les memes observations de validation et le champion version 1 (Random Forest).
Les 24 fichiers du modele telecharges depuis MinIO ont tous le meme SHA256 que les originaux.
Les preuves sont dans tracking_audit_metrics.json, model_store_audit_metrics.json
et reproducibility_metrics.json.

Captures de l'interface reelle :
[experiences](screenshots/mlflow_experiments.png),
[champion](screenshots/mlflow_champion.png),
[metriques du modele retenu](screenshots/mlflow_selected_run.png).
Le notebook 02_experimentation.ipynb presente uniquement les resultats figes.

## Reference fixe ajoutee apres la selection

Cette reference utilise la regle fixee recency_days > 90, sans apprentissage ni
reglage. Le score de classement PR/ROC est recency_days, pas une probabilite.
Elle n'intervient dans aucune selection. Le champion et ses predictions ne sont
pas recalcules ; son recu de test conserve exactement le meme SHA256.
Les identifiants, coupures et labels sont controles identiques pour les deux lignes.

| Test : 4324 observations | PR-AUC | ROC-AUC | Precision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|
| Regle fixe | 0.680002 | 0.708021 | 0.652391 | 0.719065 | 0.684107 |
| Random Forest retenu | 0.737818 | 0.766732 | 0.653671 | 0.852887 | 0.740107 |

Le Random Forest depasse la regle fixe en PR-AUC (0.737818 contre 0.680002). Le Random Forest depasse la regle fixe en ROC-AUC (0.766732 contre 0.708021). Le Random Forest depasse la regle fixe en precision (0.653671 contre 0.652391). Le Random Forest depasse la regle fixe en rappel (0.852887 contre 0.719065).
Cette comparaison est descriptive. Elle ne justifie ni reselection ni reglage sur
ce test deja consulte ; toute nouvelle decision exige des donnees futures distinctes.

Limites supplementaires : le test comporte une seule coupure, le 2011-09-01,
et 4324 observations. La stabilite sur plusieurs periodes reste a etudier.
Le Registry contient pour l'instant une seule version apprise du modele retenu.
L'etape F devra disposer d'au moins deux versions apprises pour demontrer un vrai rollback.
