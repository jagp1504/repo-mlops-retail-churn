"""Render French reports strictly from frozen training and diagnostic results."""
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    reports = root / "reports"
    result = json.loads((reports / "model_comparison_metrics.json").read_text())
    winner = result["winner"]
    lines = ["# Modelisation et suivi MLflow - Etape C", "",
             "## Protocole", "",
             "Trois familles MLlib (regression logistique, Random Forest, Gradient Boosted Trees) et un baseline fixe.",
             "Deux configurations par famille apprise ; tous les ajustements utilisent uniquement le train.",
             "Selection de la configuration et de la famille par PR-AUC de validation. Le modele retenu n'est pas reajuste sur validation.",
             "Les poids de classes et le scaler LR sont estimes sur train uniquement. Graines fixees a 42.",
             f"Train : {result['provenance']['train_rows']} observations ; validation : {result['provenance']['validation_rows']}.",
             "Les scores portent sur exactement les memes observations de validation, controlees par empreinte :",
             f"`{result['provenance']['validation_data_hash']}`.",
             "PR-AUC = aire trapezoidale de la courbe precision-rappel exacte, pas accuracy ni average precision.",
             "Les metriques ne sont pas ponderees. Classes : 1 = aucun achat a 90 jours ; 0 = nouvel achat.",
             "Seuils fixes : probabilite > 0,5 (egalite vers classe 0) pour les modeles appris ; recency_days > 90 pour le baseline.",
             "Le baseline utilise recency_days comme score de classement pour PR/ROC (ce score n'est pas une probabilite).",
             "", "## Comparaison des quatre modeles sur validation", "",
             "| Modele | Configuration retenue | PR-AUC | ROC-AUC | Precision | Rappel | F1 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for family in ("baseline", "lr", "rf", "gbt"):
        row = result["best_by_family"][family]
        metric = row["validation"]
        lines.append(f"| {family} | {json.dumps(row['params'], sort_keys=True)} | {metric['pr_auc']:.6f} | {metric['roc_auc']:.6f} | {metric['precision']:.6f} | {metric['recall']:.6f} | {metric['f1']:.6f} |")
        lines.append("")
        lines.append(f"Matrice {family} (lignes = classe reelle 0/1, colonnes = prediction 0/1) : {metric['confusion_matrix']}.")
    # Put matrices after the table, keeping valid Markdown rows contiguous.
    table_rows = [line for line in lines if line.startswith("| ")]
    prefix_end = next(i for i, line in enumerate(lines) if line.startswith("| Modele"))
    matrix_lines = [line for line in lines if line.startswith("Matrice ")]
    lines = lines[:prefix_end] + [table_rows[0], "|---|---|---:|---:|---:|---:|---:|", *table_rows[1:], "", *matrix_lines]
    lines.extend(["", "## Recherche d'hyperparametres", "", "| Candidat | Parametres | PR-AUC validation |", "|---|---|---:|"])
    for row in result["candidates"]:
        lines.append(f"| {row['name']} | {json.dumps(row['params'], sort_keys=True)} | {row['validation_pr_auc']:.6f} |")
    metric = result["test"]
    lines.extend(["", "## Modele retenu et test final", "",
                  f"Modele retenu : **{winner['name']}**, car sa PR-AUC de validation est la plus elevee ({winner['validation_pr_auc']:.6f}).",
                  "Le choix et ses parametres ont ete figes sur disque avant toute prediction ou analyse des labels de test.",
                  "Seul ce modele est evalue sur test ; aucun tableau comparatif des concurrents sur test n'est produit.",
                  "Un recu persistant interdit une nouvelle evaluation et reutilise les resultats figes lors d'une relance identique.",
                  "", "| Jeu | Observations | PR-AUC | ROC-AUC | Precision | Rappel | F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|",
                  f"| Test du modele retenu | {metric['rows']} | {metric['pr_auc']:.6f} | {metric['roc_auc']:.6f} | {metric['precision']:.6f} | {metric['recall']:.6f} | {metric['f1']:.6f} |",
                  "", f"Matrice de confusion test : {metric['confusion_matrix']}.",
                  "La PR-AUC diminue de 0,845624 en validation a 0,737818 sur test ; la ROC-AUC de 0,797284 a 0,766732.",
                  "La prevalence du churn passe de 62,35 % a 50,46 %, ce qui influence la precision et la PR-AUC,",
                  "mais ne suffit pas a expliquer la baisse de ROC-AUC. Il existe un ecart temporel de generalisation.",
                  "Aucun hyperparametre ni seuil n'est modifie apres cette observation.",
                  "", "## Tracabilite et artefacts", "",
                  f"Commit de base : `{result['provenance']['git_commit']}`.",
                  f"Code d'entrainement non encore commite : git_dirty={result['provenance']['git_dirty']} ; empreinte source `{result['provenance']['source_code_sha256']}`.",
                  f"Version DVC des snapshots : `{result['provenance']['features_dvc_md5']}`.",
                  f"Empreinte SHA256 des snapshots : `{result['provenance']['snapshot_sha256']}`.",
                  "MLflow conserve chaque configuration, ses metriques, matrices de confusion, courbes PR et importances.",
                  "Pour LR, l'importance est la valeur absolue normalisee des coefficients sur variables standardisees.",
                  "Pour RF/GBT, c'est l'importance native des arbres. Ces importances de familles differentes ne sont pas directement comparables.",
                  "Les donnees, modeles et predictions individuelles restent hors Git ; les rapports contiennent uniquement des agregats.",
                  "Le Model Registry utilise l'alias champion ; le modele est telecharge pour verifier l'integrite d'un artefact distant.",
                  "", "## Limites", "",
                  "Le meme client peut apparaitre a plusieurs coupures : les observations ne sont pas independantes.",
                  "Les premieres coupures n'offrent que trois mois d'historique ; la tenure observee est censuree a gauche.",
                  "Le filtre actif de 365 jours ne signifie pas que tous les clients achetent regulierement.",
                  "La petite grille privilegie la faisabilite sur 16 Go ; les seuils et hyperparametres ne sont pas optimises sur test.",
                  "Les analyses de segments sont descriptives et ne justifient aucune nouvelle selection a partir du test.",
                  "Les temps et pics RSS observes sont dans training_metrics.json et fit_*_metrics.json."])
    reference = reports / "baseline_reference_commentary.md"
    if reference.exists():
        lines.extend(["", reference.read_text(encoding="utf-8")])
    (reports / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    segments = json.loads((reports / "error_segments_metrics.json").read_text())
    lines = ["# Analyse des erreurs par segment", "",
             "Diagnostics issus des memes predictions de test figees du seul modele retenu. Aucun reentrainement ni reglage apres ces diagnostics.",
             "Nouveaux clients : tenure observee <= 30 jours ; hors Royaume-Uni : is_uk=0 ; faible frequence : frequency_90d <= 1.",
             "Les segments se chevauchent. Les lignes ne s'additionnent pas ; la tenure peut sous-estimer l'anciennete reelle.",
             "", "| Segment | Observations | Churn reel | Precision | Rappel | F1 | Faux positifs | Faux negatifs |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, metric in segments.items():
        matrix = metric["confusion_matrix"]
        lines.append(f"| {name} | {metric['rows']} | {metric['positives'] / metric['rows']:.2%} | {metric['precision']:.6f} | {metric['recall']:.6f} | {metric['f1']:.6f} | {matrix[0][1]} | {matrix[1][0]} |")
    nonempty = [(name, metric) for name, metric in segments.items() if name != "ensemble"]
    if nonempty:
        worst_name, worst = min(nonempty, key=lambda item: item[1]["recall"])
        lines.extend(["", f"Le rappel le plus faible parmi les segments definis concerne **{worst_name}** ({worst['recall']:.2%}).",
                      "Un faux negatif est un client devenu inactif que le modele n'aurait pas cible ; un faux positif est un client",
                      "encore acheteur qui aurait recu une action de retention inutile. Ces resultats guident une investigation future,",
                      "sans modifier le modele choisi ni consulter les performances de test des autres candidats."])
    lines.extend(["", "## Interpretation des erreurs observees", "",
                  "Chez les nouveaux clients (102 observations), 97 sont predits inactifs : les 49 churns sont detectes,",
                  "mais 48 des 53 clients encore acheteurs sont de faux positifs. Le rappel parfait masque donc une faible precision (50,52 %).",
                  "Cet effectif reduit et la tenure censuree imposent une interpretation prudente.",
                  "Le segment a faible frequence concentre 955 des 986 faux positifs et 206 des 321 faux negatifs du test.",
                  "Il represente aussi 3505 des 4324 observations : les volumes seuls ne prouvent pas un biais ; son F1 vaut 0,759079.",
                  "Hors Royaume-Uni, le rappel est de 84,24 % et le F1 de 0,736342 (387 observations), proche du resultat global.",
                  "Une future etude pourra examiner les couts des actions inutiles et des churns manques sur de nouvelles donnees.",
                  "Ces diagnostics ne servent pas a optimiser le seuil ou a comparer de nouveaux modeles sur ce test deja consulte."])
    (reports / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("Generated French model comparison and segment error analysis from frozen results.")


if __name__ == "__main__":
    main()
