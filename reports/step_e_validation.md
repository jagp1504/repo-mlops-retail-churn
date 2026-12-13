# Validation de l'etape E - deploiement et observabilite

Rapport tenu a jour pendant l'etape E. Chaque section indique ce qui a ete mesure
reellement ; aucune donnee de test n'est utilisee et aucun modele n'est reentraine.

## E0 - Reproduction DVC en une commande

| Controle | Resultat mesure |
|---|---|
| `dvc status` | « Data and pipelines are up to date. » |
| `dvc repro` | 6 etapes sur 6 sautees (download a export_serving) |
| Etape `train` via le runner | experience figee reutilisee, aucun ajustement, aucun scoring du test, aucun conteneur lance |
| Recus d'entrainement et de test | octets identiques (SHA256 du recu de test inchange) |
| Etape `export_serving` | meme foret, parite 2,2e-16 sur 512 observations de validation, Registry version 1 |
| Sorties DVC | seul `receipt_identity.json` ajoute a `data/models` ; toutes les empreintes de sortie inchangees |
| CI locale (Docker, Python 3.12) | 137 tests reussis, 0 ignore, couverture 87,44 % (seuil 70 %) |

L'identite de l'experience et sa migration sont decrites dans `docs/decisions.md`
(section « Identite de l'experience figee »).

## E1 - Fiabilite de l'API

Scenario reel : MLflow arrete, conteneur API redemarre, MLflow relance 20 s plus tard.

| Controle | Resultat mesure |
|---|---|
| `/health/live` pendant la panne | 200 |
| `/health/ready` et `/model-info` pendant la panne | 503 |
| Journal | `model_load_failed` essais 1, 2, 3 avec type d'erreur seul et delai 1, 2, 4 s |
| Disponibilite apres le retour de MLflow | 11,4 s, chargement a l'essai 4 |
| Redemarrages du conteneur | 0 |
| Smoke apres retour | prediction de l'exemple synthetique identique a l'etape D, entree invalide 422 |
| Population active (contrat) | 42 866 observations train/validation reelles conformes, aucune exception |
| CI locale (Docker, Python 3.12) | 145 tests reussis, 0 ignore, couverture 87,74 %, smoke HTTP avec vivacite |

La premiere version (chargement avant de servir) a echoue a ce test : la vivacite
etait injoignable. Elle a ete remplacee ; le test unitaire correspondant echoue sur
l'ancien comportement. Preuves : `reports/e1_api_reliability_metrics.json`.
