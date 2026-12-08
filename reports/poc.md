# Preuve de concept - Etape A

Execution du 7 decembre 2026 (heure de Toronto ; fichiers JSON horodates en UTC).
Perimetre : extraction verifiee, conversion des deux feuilles, comptage Spark et test Delta.
Aucun nettoyage, aucune feature, aucun entrainement (etapes B a G non commencees).

## Resultats mesures sur le fichier complet

| Indicateur | Valeur |
|---|---:|
| Year 2009-2010 | 525,461 |
| Year 2010-2011 | 541,910 |
| Total pandas / Parquet | 1,067,371 |
| Total Spark | 1,067,371 |
| Clients distincts non manquants | 5,942 |
| Customer ID manquant | 243,007 |
| Pourcentage manquant | 22.766873 % |
| Lignes d'annulation | 19,494 |
| Premiere transaction | 2009-12-01 07:45:00 |
| Derniere transaction | 2011-12-09 12:50:00 |

Les annulations sont les **lignes** dont `Invoice` commence par C, sans distinction de casse.
Le nombre ne represente pas les factures distinctes. Les clients sont comptes sur toutes les
lignes, y compris les annulations ; les identifiants manquants sont exclus de ce seul comptage.
Les dates sont les heures du fichier source, sans fuseau explicite.
Les identifiants Customer ID sont des entiers pandas nullables (`Int64`).
Invoice et StockCode restent des chaines ; `source_sheet` conserve l'origine de chaque ligne.

## Temps et memoire

| Etape / environnement | Temps (s) | Pic RSS agrege mesure (MiB) |
|---|---:|---:|
| Verification SHA256 du ZIP existant / Windows Python 3.13 | 1.107 | 35.21 |
| Excel (2 feuilles) vers Parquet / Windows Python 3.13 | 226.076 | 621.41 |
| Session Spark + count + test Delta + arret / Docker Python 3.12 | 76.685 | 1229.84 |

Le `read.parquet(...).count()` seul dure **9.560 s**.
Le pic Spark couvre toute la session, y compris la JVM et le petit test Delta ; il ne s'agit
pas d'une mesure isolee du count. Spark peut compter depuis les metadonnees Parquet : ce test
ne remplace pas une analyse complete du contenu avec Spark.
Mesure par `psutil` : somme des RSS du processus Python et de ses descendants,
echantillonnee toutes les 50 ms (pic observe, non maximum instantane garanti).
Chaque etape est lancee dans un nouveau processus. La construction de l'image Docker
n'est pas comprise ; le premier demarrage Spark inclut la resolution des JAR Delta.
Les memoires Windows et Linux ne sont pas directement comparables.

## Integrite et anomalies preservees

- ZIP reutilise, sans nouveau telechargement : 45 622 418 octets.
- SHA256 : `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`.
- `data/raw/manifest.json` : URL, empreinte, taille, `verified_at` ; `downloaded_at: null`
  car la date du telechargement initial n'est pas connue. Aucune date inventee.
- Quatre cellules Description numeriques (3 puis 1 par feuille) preservees comme texte,
  avec un avertissement JSON par feuille. Aucune ligne supprimee.
- Les 243 007 identifiants manquants sont conserves et signales dans les logs.
- Les timestamps Parquet sont en microsecondes pour la compatibilite Spark.

## Validation et environnement

- 14 tests pytest verts ; Ruff propre. Preuve machine : `pytest.xml`, `validation.txt`.
- Tests ecrits avant implementation : collecte initialement en echec (package absent),
  puis tests de regression en echec pour la precision ns/us et les Description mixtes.
- HTTP simule : cache valide sans reseau, telechargement reussi, mauvais checksum,
  retries avec backoff exponentiel, epuisement des tentatives, cache corrompu.
- Petit Excel de test : deux feuilles, identifiants manquants, codes texte,
  provenance, Description mixte et schema timestamp. Archive ambigue rejetee.
- Spark 4.0.1, Delta Lake 4.0.0, `local[4]`, driver 4g, Java 17.
- Delta valide par ecriture et relecture de 3 lignes synthetiques dans un dossier temporaire.
  Aucune table bronze/silver creee.
- Le probe Windows a echoue avant creation de session : Ivy ne trouve pas le JAR ANTLR
  via le cache Maven local dont le chemin contient un espace. Preuve : `spark_windows_probe.json`.
  Aucun bricolage Hadoop/winutils. Verification effectuee dans Docker.

## Reproduction

Voir `README.md` pour les commandes Windows et Docker. Preuves detaillees :
`download_metrics.json`, `convert_metrics.json`, `spark_metrics.json`.
Les donnees brutes et Parquet sont ignorees par Git ; le versionnage DVC viendra aux etapes suivantes.

## Source

Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D. Licence CC BY 4.0.
Citation et licence verifiees sur la page officielle le 7 decembre 2026 :
https://archive.ics.uci.edu/dataset/502/online+retail+ii.

## Prochaine etape

Faire relire l'etape A avant de commencer B : bronze/silver Delta, regles de qualite
comptees et documentees, puis features et labels temporels sans fuite de donnees.
