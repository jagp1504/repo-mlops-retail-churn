# Decisions techniques - Data Engineering

## Spark dans Docker

Toutes les executions Spark/Delta se font dans Docker : Python 3.12, Java 17,
Spark 4.0.1 et Delta Lake 4.0.0. Sous Windows, Ivy echoue lors de la resolution
des JAR si le chemin du cache Maven contient un espace. Le conteneur utilise
un chemin Linux stable et evite les adaptations locales Hadoop/winutils.
Ressources : local[4], driver 4g, limite du conteneur 6 Go et 4 CPU.
Les donnees sont montees depuis le depot ; elles ne sont pas dans l'image ni dans Git.

## Bronze et Silver

Bronze conserve les colonnes originales, les lignes, source_sheet et ajoute
ingested_at (UTC) et source_sha256. Le column mapping Delta permet les espaces
dans les noms de colonnes. Silver utilise des noms snake_case et des types explicites.
Chaque ligne suit la premiere regle applicable, dans cet ordre : identifiant client absent,
type/champ requis invalide, prix <= 0, code hors marchandises, signe de quantite invalide,
doublon exact, puis annulation dirigee vers les retours. Les comptes sont sequentiels.
Les descriptions nulles sont conservees. Les prix non finis, identifiants/quantites
non entiers et dates illisibles sont invalides. Une facture C doit avoir une quantite
negative ; un achat doit avoir une quantite positive. Les espaces des codes/factures/pays
sont retires et les StockCodes sont mis en majuscules avant deduplication.

Les codes produits doivent respecter 5 chiffres puis zero ou plusieurs lettres.
Ce choix conserve les variantes de produits et exclut POST, M, D, DOT, frais et
ajustements. Il peut exclure des produits atypiques : hypothese explicite a auditer.
La deduplication porte sur les huit champs metier normalises, sans source_sheet ni
metadonnees. Les annulations valides sont conservees dans une table Delta de retours.
Les quantites absolues > 10 000 sont marquees, sans suppression ni plafonnement.
Ce seuil fixe ne depend pas du test. Il preserve les grosses commandes et leurs annulations.

## Features et cible

Une observation est un couple (client, coupure mensuelle). Seuls les clients ayant
au moins un achat Silver dans [coupure - active_window_days, coupure), avec
active_window_days=365, appartiennent a la population. Les clients deja inactifs depuis
plus d'un an ne sont donc plus repetes a chaque coupure avec un label churn=1.
Le jour exactement a la borne de 365 jours est inclus. Les features des clients retenus
gardent tout l'historique disponible : le filtre definit la population, pas la longueur
de toutes les features. Le parametre est configure dans configs/pipeline.yaml.
Chaque feature utilise strictement des transactions anterieures a la coupure.
Une transaction exactement a la coupure appartient au label, jamais aux features.

- Recence et anciennete : differences en jours calendaires depuis le dernier/premier achat.
- Frequences : factures distinctes dans [coupure - N jours, coupure), N = 30/90/180/365.
- Montants : somme quantite * prix dans les memes fenetres ; zero si aucune transaction.
- Panier moyen : montant historique total / nombre historique de factures distinctes.
- Produits distincts : nombre historique de StockCodes distincts.
- Intervalles : une date minimale par facture, lag par client, puis moyenne et ecart-type
  d'echantillon des intervalles en jours (secondes / 86 400). Zero si pas assez d'intervalles.
- Ratio de retours : unites retournees / (unites achetees + unites retournees), sur tout
  l'historique disponible. Les retours ne sont pas apparies a une commande d'origine.
- Pays : UK ou autre selon le dernier achat ; egalites departagees par facture/code/pays.
- Tendance : (montant des 90 derniers jours - montant des 90 jours precedents) /
  (montant des 90 jours precedents + 1 GBP), ce qui definit aussi le cas sans historique precedent.

Le label churn=1 signifie aucun achat Silver dans [coupure, coupure+90 jours).
Une annulation seule ne rend pas le client actif. Les horizons incomplets sont exclus,
avec un avertissement et un compteur. La fin disponible est prise au 2011-12-09 a minuit,
par prudence, bien que le fichier contienne aussi des transactions ce jour-la.

## Separation temporelle et limites

Train : coupures mensuelles du 2010-03-01 au 2011-01-01 (11 coupures).
Validation : 2011-05-01 et 2011-06-01. Test : 2011-09-01.
La coupure 2011-10-01 demandee dans la configuration sert a verifier son exclusion
automatique : son horizon depasse la fin des donnees.
Le dernier horizon train finit le 2011-04-01, avant la validation ; le dernier horizon
validation finit le 2011-08-30, avant le test. Les coupures intermediaires sont volontairement
omises pour eviter le chevauchement des labels avec les features du jeu suivant.
Les labels peuvent se chevaucher entre coupures d'un meme jeu : les observations ne sont
pas independantes. Un client peut appartenir a plusieurs jeux ; la separation porte sur le temps,
comme lors de predictions repeteees en production. Aucun randomSplit, aucun scaler appris ici.
Les mois anterieurs au debut du fichier sont inconnus ; les fenetres initiales sont donc tronquees.
L'inactivite observee a 90 jours ne prouve pas un depart definitif.

Source des donnees : Chen, D. (2012), Online Retail II, UCI, CC BY 4.0,
https://doi.org/10.24432/C5CG6D.

## Limite d'historique au debut du train

La premiere coupure (2010-03-01) ne dispose que d'environ trois mois d'historique depuis
le 2009-12-01. Une fenetre nominale de 365 jours ne cree pas les mois absents du fichier.
La tenure observee est plafonnee par la date initiale et sous-estime l'anciennete reelle.
Les fenetres de 180/365 jours sont aussi tronquees ; leurs montants/frequences ne sont
pas extrapoles. Cette censure a gauche limite la comparabilite des premieres coupures.

## Population active : avant / apres

| Jeu | Observations avant | Churn avant | Observations apres | Churn apres |
|---|---:|---:|---:|---:|
| train | 34333 | 52.235459% | 34223 | 52.105309% |
| validation | 9705 | 65.842349% | 8643 | 62.351036% |
| test | 5224 | 57.197550% | 4324 | 50.462535% |

## Modelisation et selection (Etape C)

Chaque candidat est ajuste sur le meme train temporel. La validation compare deux
regParam pour LR, deux profondeurs RF et deux profondeurs GBT. Les poids equilibres
sont calcules sur train ; StandardScaler est ajuste dans le pipeline LR sur train.
La selection maximise exclusivement la PR-AUC de validation, sur des observations
verifiees identiques par empreinte. Les egalites exactes suivent l'ordre fixe des noms.
Le baseline predit churn si recency_days > 90 ; son score de classement est la recence.
Les modeles appris utilisent la probabilite de classe 1 et un seuil fixe de 0,5.
La PR-AUC est l'aire trapezoidale de la courbe precision-rappel, pas average precision.
Les metriques ne sont pas ponderees. Aucun seuil ou choix n'est ajuste sur test.

La configuration gagnante est ecrite avant de lire les predictions/labels de test.
Seul ce modele est evalue sur test, sans reentrainement sur validation. Un recu
persistant est cree avant l'evaluation ; une relance identique reutilise ses resultats.
Une nouvelle experience apres modification exige une revue explicite du protocole
de holdout. DVC preserve le dossier des modeles pour ne pas supprimer ce verrou.
Les diagnostics de segments utilisent les predictions de test deja figees.

## Ressources et suivi MLflow

Les ajustements Spark sont executes avec local[4], driver 4g et un conteneur limite
a 6 Go. Le runner arrete exclusivement les services du projet avant Spark, attend
la fin de la JVM, puis demarre MLflow/PostgreSQL/MinIO pour publier les artefacts.
Les resultats et modeles sont donc d'abord sauvegardes localement hors Git.
MLflow enregistre ensuite les sept essais, les configurations, courbes, matrices,
importances, empreintes de donnees et commit de base. Si le code est non commite,
git_dirty=true et une empreinte SHA256 de la source rendent cet etat explicite.
Le modele retenu est enregistre avec l'alias champion. Une relecture et un checksum
d'un artefact depuis le serveur verifient le chemin de stockage reel.

Le backend relationnel est PostgreSQL ; les artefacts sont dans un bucket MinIO prive,
via le proxy MLflow. Les clients n'ont pas besoin de connaitre les secrets S3.
Les secrets aleatoires sont generes dans .env, ignore par Git ; .env.example n'a que
des valeurs de remplacement. Les ports publies sont limites a localhost et le port
PostgreSQL propose est 55432 pour eviter le port habituel 5432.

Le conteneur d'entrainement utilise MLflow 3.1.3 et PyArrow 20.0.0 pour respecter sa
contrainte pyarrow<21 ; le conteneur d'ingestion conserve les versions validees en A/B.
DVC 3.63.0 utilise pathspec 0.12.1 pour eviter une incompatibilite constatee avec la branche 1.x.
Les images MinIO officielles ayant refuse les pulls, Dockerfile.minio construit
une revision fixe du depot officiel, avec checksum de l'archive et licence conservee.
La revision et l'empreinte sont dans reports/minio_build_metrics.json ; aucun miroir
tiers n'est utilise. Le build est fait avant les entrainements pour contenir la memoire.

## Reproduction DVC

dvc.yaml decrit download -> convert -> prepare -> train -> publish -> export_serving. dvc.lock contient
les empreintes des donnees ; le cache et le stockage local restent hors Git.
Le runner selectionne le Python du venv pour les etapes natives et Docker pour Spark.
Une reproduction sans changement reutilise les resultats et ne reevalue pas le test.
Le stockage local data/dvc-store sert de destination DVC ; les donnees restent aussi
telechargeables depuis la source publique pour une reconstruction sans cache local.
La promotion dans le Registry est idempotente pour un meme essai selectionne.

Le serveur MLflow utilise SQLAlchemy 2.0.44 (requirements-tracking.txt) : un test
de regression reproduit l'import manquant avec 2.1 avant ce verrouillage.
Cette contrainte concerne le backend SQL ; elle ne change pas les modeles ajustes
ni leurs predictions figees. Le recu de test est conserve pendant la publication.

## Identite de l'experience figee (etape E0)

L'empreinte d'origine de `train.py` inclut le commit Git et tout le dossier `src/`.
Apres l'ajout de l'API, chaque commit rendait `dvc repro` impossible : l'etape `train`
refusait (a raison) une experience qu'elle croyait differente. L'empreinte d'origine
reste inchangee dans les recus ; elle identifie toujours la selection evaluee sur le test.

Une identite separee, `data/models/receipt_identity.json`, garde seulement ce qui peut
changer les modeles ajustes ou la mesure du test : une liste explicite de fichiers
d'entrainement (`training/identity.py`), le hash DVC et le hash des snapshots,
l'archive source et la configuration `training`. Les fichiers de publication, la
reference de test, l'API et le monitoring en sont exclus. Un nouveau fichier non classe
dans `training/`, `features/` ou `evaluation/` fait echouer le controle.

La migration (`tools/migrate_training_identity.py`) n'ecrit cette identite qu'apres une
chaine de preuves. L'arbre source de l'entrainement a ete retrouve dans l'image Docker
d'entrainement construite le meme soir ; son hash est exactement `source_code_sha256`
du recu. L'empreinte du recu est recalculee a partir de sa provenance et de la
configuration actuelle, et le recu de test est complet pour cette empreinte. Les
fichiers d'entrainement sont identiques entre cet arbre et le code actuel ; les hash DVC,
des snapshots et de l'archive correspondent. Les trois seuls fichiers differents
(reference de test, aide au televersement, publication MLflow) s'executent apres le recu.
Aucun recu n'est modifie.

Le runner verifie cette identite avant de lancer Spark. Les metriques de `train` sont
`persist` pour que DVC ne les supprime pas avant une reutilisation. La liste des
services a arreter avant Spark est dans `tools/stack_control.py`, hors des dependances
DVC : elle gere seulement la memoire et ne change ni les donnees ni les modeles.
Les changements du runner ont ete enregistres par `dvc commit`, sans execution, apres
controle des sorties : seul `receipt_identity.json` est ajoute a `data/models`.

Limite : sur une machine propre, les snapshots Delta regeneres n'ont pas les memes
octets (journal Delta horodate). Cette reconstruction est alors une nouvelle experience
et doit etre traitee explicitement, sans effacer les recus de test.

## Fiabilite de l'API (etape E1)

Vivacite et disponibilite sont separees. `/health/live` indique seulement que le
processus repond ; `/health/ready` exige le modele charge. Le HEALTHCHECK Docker
utilise la disponibilite, et `restart: unless-stopped` ne relance le conteneur que si
le processus s'arrete : une panne du Registry ne provoque donc pas de boucle de redemarrage.

Une premiere version chargeait le modele une fois avant de servir. Le test de panne
reel l'a refusee : le client MLflow reessaie lui-meme (7 essais, 120 s par defaut), le
demarrage restait bloque et meme la vivacite etait injoignable. Le chargement se fait
maintenant toujours en arriere-plan, avec un recul exponentiel plafonne a 30 s, et
l'image limite le client MLflow (0 reessai, 30 s). Mesure reelle : vivacite pendant la
panne, disponibilite 11,4 s apres le retour de MLflow, aucun redemarrage
(`reports/e1_api_reliability_metrics.json`).

Le contrat refuse aussi les clients hors population active, avec la meme definition
qu'a l'entrainement : `frequency_365d >= 1` et `recency_days <= tenure_days`. Les
42 866 observations train/validation reelles respectent ces regles (aucune exception).

`docker-compose.yml` n'est plus une dependance DVC de `publish` : il decrit la
disposition des services (API, puis monitoring). Le serveur de suivi est defini par
`Dockerfile.training`, `requirements-tracking.txt` et `tools/start_tracking.py`,
qui restent des dependances.

## Publication des artefacts sur une petite machine

Les modeles ajustes sont publies fichier par fichier, de facon sequentielle,
avec conservation des chemins et octets d'origine. Un test couvre ces chemins.
Le serveur utilise un worker Gunicorn et quatre threads, avec timeout borne.
Des blocages et avertissements de parsing HTTP ont ete observes pendant les
premiers transferts ; la publication est reprise par run sans refaire les fits
ni les predictions de test. Les parametres S3 de checksum sont fixes a
when_required pour la compatibilite du stockage local ; un audit SHA256 de
tous les fichiers du champion verifie leur integrite apres telechargement.
Le controle du tracking confirme sept runs termines, un jeu de validation
identique et des metriques de test sur le seul run selectionne.

## Reference de test et limites temporelles

La regle recency_days > 90 est une reference fixe, sans fit ni selection sur test.
Son evaluation descriptive ajoutee apres revue ne modifie ni le champion, ni son
recu de test, ni les resultats figes des modeles appris. Les observations sont
verifiees identiques. Le test est une seule coupure (2011-09-01, 4324 observations).
Le Registry contient actuellement une seule version apprise ; au moins deux
versions apprises seront necessaires pour demontrer le rollback a l'etape F.


## Service sans Spark et preparation reproductible (etape D)

La foret Spark 4 choisie est exportee en MLflow pyfunc dans un second modele
Registry, `retail-churn-api`. Le modele original `retail-churn` reste intact.
Le runtime API ne contient ni Spark ni JVM : cela reduit sa memoire et son
temps de demarrage. Le chargement se fait toujours depuis le Registry.
Le contrat accepte exactement les 19 features, puis normalise leurs types
en double pour la signature MLflow apres validation stricte de la requete.

L'export prend uniquement en charge un VectorAssembler suivi d'une foret
binaire Spark 4, avec splits continus, poids egaux et seuils de classes par
defaut. Les autres pipelines echouent explicitement. Les probabilites sont
les moyennes des distributions normalisees des feuilles ; le test <= des
branches conserve la semantique Spark. La parite est controlee uniquement
sur validation, a 1e-12 pres, avec classes identiques avant promotion.
Ce choix reste lie au format de persistance Spark 4 et doit etre revalide
avant une migration de version ou de famille de modele.

`python tools/prepare_serving.py` orchestre telechargement, arret des services,
conversion, parite Spark, redemarrage du suivi et publication idempotente.
Le runner DVC arrete aussi explicitement le profil serving avant Spark.
Un changement de ce runner invalide ses dependances DVC : `dvc status` peut
donc annoncer des etapes modifiees, meme si les donnees restent identiques.
Ne pas lancer une reproduction forcee ni effacer les recus pour masquer
cet etat ; examiner le protocole avant toute nouvelle experience de test.

## Tests d'orchestration et isolation CI

Les tests d'integration executent les vrais controleurs Bronze/Silver/features,
puis ajustement, selection, evaluation et publication sur des donnees temporaires
synthetiques. Ils verifient la reconciliation des rejets, la stabilite des
snapshots, la meme population de validation, les metriques de test uniquement
sur le gagnant, la conservation du recu et l'idempotence du Registry.
Les services reseau sont testes separement avec PostgreSQL/MinIO et une API HTTP.
Le seuil reste 70 % pour tous les modules retail_churn, sans exclusion.
Les jeux train/validation/test des tests sont exclusivement synthetiques ;
ils n'accedent jamais au holdout reel ni a son recu.


## Cible CD choisie : runner GitHub temporaire

L'environnement temporaire GitHub a ete choisi pour l'etape D. La CI reste sur
des runners Ubuntu heberges ; aucun runner public n'est installe sur le poste
personnel. Le CD ne s'execute qu'apres la reussite de CI pour un push de main
du meme depot. Le checkout et l'artefact sont lies respectivement au SHA et
a l'identifiant exacts de cette execution reussie.

La publication utilise GHCR. Le job de test telecharge le digest retourne par
la publication, puis compare l'identifiant de l'image a celui du conteneur
effectivement lance. Les tags restent pratiques pour la consultation, mais ne
servent pas de reference mutable au test de deploiement.
Seules les images de support sont construites dans ce job ; ni reconstruction
de l'API, ni entrainement, ni consultation des donnees reelles.

Le modele synthetique verifie en CI est archive avec des chemins relatifs
explicites. Le deploiement recalcule l'empreinte de forest.json et exige la
preuve de parite sur 10 000 lignes avant publication dans le Registry temporaire.
Un test controle le contenu exact de l'archive et l'exclusion des autres fichiers.
Les services sont nettoyes par le controleur et par une etape always du workflow.
Les preuves JSON precisent le registre, le digest, l'identite de l'image et
la nature locale ou GitHub de l'execution. Une validation locale par registre
localhost est distincte d'une publication GHCR et d'une preuve Actions distante.

Limite assumee : le service ne survit pas a la fin du job et n'est pas une URL
de demonstration permanente. Les observations durables et la supervision seront
traitees dans les etapes suivantes, apres revue de D.

References : [artefacts entre executions](https://github.com/actions/download-artifact),
[declencheur workflow_run](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_run).
