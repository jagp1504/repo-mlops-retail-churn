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
