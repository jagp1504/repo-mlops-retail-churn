"""Measured Step B: Bronze, audited Silver, historical snapshots and EDA summaries."""
import argparse
import json
import logging
from pathlib import Path

from pyspark.sql import functions as F

from retail_churn.config import load_config
from retail_churn.features.build_features import build_features
from retail_churn.features.labels import attach_labels
from retail_churn.logging_setup import configure_logging
from retail_churn.measurement import measure
from retail_churn.preprocessing.bronze import write_bronze
from retail_churn.preprocessing.silver import clean
from retail_churn.spark_session import create_spark
from retail_churn.training.split import validate_cutoffs


def save_json(path, values):
    Path(path).write_text(json.dumps(values, indent=2, default=str) + "\n", encoding="utf-8")


def write_quality_report(reports, audit, splits):
    names = {
        "missing_customer_id": "Identifiant client manquant",
        "invalid_types_or_required_fields": "Type invalide ou champ obligatoire absent",
        "nonpositive_price": "Prix nul ou negatif",
        "non_product_stock_code": "Code hors marchandises (5 chiffres + lettres facultatives)",
        "invalid_quantity_sign": "Quantite nulle ou signe incompatible avec la facture",
        "exact_duplicates": "Doublons exacts sur les 8 champs metier normalises",
        "cancellations_to_returns": "Annulations separees vers la table des retours",
    }
    lines = ["# Qualite des donnees - Etape B", "", "## Comptage sequentiel des regles", "",
             "Une ligne est attribuee a sa premiere regle applicable. Les volumes ne se chevauchent pas.",
             "Les annulations valides sont conservees dans une table distincte, pas detruites.", "",
             "| Regle | Avant | Retirees du flux achats | Apres |", "|---|---:|---:|---:|"]
    for rule in audit["rules"]:
        lines.append(f"| {names[rule['rule']]} | {rule['before']} | {rule['removed']} | {rule['after']} |")
    lines.extend(["", f"Bronze : **{audit['input_rows']}** lignes. Silver achats : **{audit['purchase_rows']}**.",
                  f"Retours valides : **{audit['return_rows']}** lignes. Clients acheteurs : **{audit['purchase_customers']}**.",
                  "", "## Valeurs extremes et validation", "",
                  f"Seuil fixe : |quantite| > {audit['outlier_threshold_units']} unites.",
                  f"Achats signales : {audit['outlier_purchase_rows']} ; retours signales : {audit['outlier_return_rows']}.",
                  "Ces lignes sont conservees et marquees `is_quantity_outlier` ; aucune borne n'est apprise sur le futur.",
                  f"Quantite maximale des achats : {audit['max_purchase_quantity']} ; minimum des retours : {audit['min_return_quantity']}.",
                  "Les types invalides, prix non finis, champs date/facture/code/pays absents et identifiants non entiers",
                  "sont rejetes explicitement. Les descriptions manquantes sont permises (non utilisees comme feature).",
                  "Les doublons excluent source_sheet et metadonnees d'ingestion ; une copie est gardee.",
                  "Le motif des codes marchandises conserve les suffixes alphabetiques et exclut frais, ajustements et codes inconnus.",
                  "Il peut aussi exclure des articles atypiques : limite documentee, a revoir avec une expertise metier.",
                  "Les nombres par regle sont visibles dans les logs JSON et `silver_metrics.json`.",
                  "", "## Observations temporelles", "",
                  "Population active : au moins un achat Silver dans [coupure - 365 jours, coupure).",
                  "Un client peut apparaitre a plusieurs coupures et dans plusieurs jeux. Une observation = (client, coupure).",
                  "Les clients distincts des jeux ne s'additionnent donc pas. Aucune separation aleatoire.",
                  "Le label vaut 1 sans achat dans [coupure, coupure + 90 jours), sinon 0.", "",
                  "| Jeu | Coupures | Clients distincts | Observations | Churn |", "|---|---|---:|---:|---:|"])
    for name in ("train", "validation", "test"):
        stats = splits[name]
        lines.append(f"| {name} | {', '.join(stats['cutoffs'])} | {stats['customers']} | {stats['observations']} | {stats['churn_rate']:.6%} |")
    lines.extend(["", "Les fenetres de labels du train finissent avant la premiere coupure de validation ;",
                  "celles de validation finissent avant le test. Les coupures censurees sont exclues et comptees.",
                  "La derniere date exploitable est traitee de facon conservative a minuit.",
                  "Ce taux mesure une inactivite a 90 jours, pas une resiliation definitive.",
                  "", "## Temps et memoire observes", "",
                  "| Etape | Temps (s) | Pic RSS agrege (MiB) |", "|---|---:|---:|"])
    for stage in ("bronze", "silver", "features", "eda"):
        metric = json.loads((reports / f"{stage}_metrics.json").read_text())
        lines.append(f"| {stage} | {metric['seconds']} | {metric['peak_tree_rss_mib']} |")
    lines.extend(["", "RSS de Python et descendants (JVM), echantillonne toutes les 50 ms. Le pic inclut la memoire",
                  "deja allouee par la session partagee ; les etapes ne sont pas lancees dans des JVM distinctes.",
                  "Voir `docs/decisions.md` pour les definitions et `notebooks/01_exploration.ipynb` pour les figures.",
                  "Source : Chen, D. (2012), Online Retail II, UCI, https://doi.org/10.24432/C5CG6D, CC BY 4.0."])
    comparison_path = reports / "population_comparison_metrics.json"
    if comparison_path.exists():
        comparison = json.loads(comparison_path.read_text())
        lines.extend(["", "## Population active : avant / apres", "",
                      "Le filtre configurable active_window_days=365 exclut les clients deja inactifs depuis plus d'un an.",
                      "Les features des clients retenus utilisent tout l'historique observe, sans tronquer leur anciennete a 365 jours.",
                      "", "| Jeu | Observations avant | Churn avant | Observations apres | Churn apres |",
                      "|---|---:|---:|---:|---:|"])
        for name in ("train", "validation", "test"):
            before, after = comparison["before"][name], splits[name]
            lines.append(f"| {name} | {before['observations']} | {before['churn_rate']:.6%} | {after['observations']} | {after['churn_rate']:.6%} |")
        lines.extend(["", "Les premieres coupures de train disposent seulement d'environ trois mois d'historique.",
                      "La fenetre active de 365 jours ne peut pas etre verifiee avant le debut du fichier (2009-12-01).",
                      "La tenure observee est plafonnee par ce debut : elle sous-estime l'anciennete reelle des clients."])
    (reports / "data_quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--snapshots-only", action="store_true")
    args = parser.parse_args()
    configure_logging()
    config = load_config(args.config)
    root = Path(args.config).resolve().parent.parent
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    paths = {name: str(root / path) for name, path in config["engineering"]["paths"].items()}
    spark = create_spark(config)
    spark.sparkContext.setLogLevel("WARN")
    log = logging.getLogger("data_engineering")
    try:
        if args.snapshots_only:
            bronze = spark.read.format("delta").load(paths["bronze"])
            purchases = spark.read.format("delta").load(paths["purchases"])
            returns = spark.read.format("delta").load(paths["returns"])
            audit = json.loads((reports / "silver_metrics.json").read_text())
        else:
            with measure(reports / "bronze_metrics.json") as metric:
                raw = spark.read.parquet(config["data"]["parquet"])
                write_bronze(raw, paths["bronze"], config["data"]["sha256"])
                bronze = spark.read.format("delta").load(paths["bronze"])
                metric["rows"] = bronze.count()
                if metric["rows"] != config["data"]["expected_rows"]:
                    raise ValueError("Bronze count differs from expected raw count")
            with measure(reports / "silver_metrics.json") as metric:
                purchases, returns, audit = clean(bronze, config["engineering"]["outlier_quantity"])
                for frame, name in ((purchases, "purchases"), (returns, "returns")):
                    (frame.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(paths[name]))
                purchases = spark.read.format("delta").load(paths["purchases"])
                returns = spark.read.format("delta").load(paths["returns"])
                if purchases.count() != audit["purchase_rows"] or returns.count() != audit["return_rows"]:
                    raise ValueError("Written Silver counts do not reconcile")
                audit.update(purchase_customers=purchases.select("customer_id").distinct().count(),
                             max_purchase_quantity=purchases.agg(F.max("quantity")).first()[0],
                             min_return_quantity=returns.agg(F.min("quantity")).first()[0])
                metric.update(audit)
        with measure(reports / "features_metrics.json") as metric:
            horizon = config["labels"]["horizon_days"]
            end = config["engineering"]["data_end"]
            requested = config["engineering"]["cutoffs"]
            cutoffs = validate_cutoffs(requested, horizon, end)
            excluded = {name: len(requested[name]) - len(cutoffs[name]) for name in cutoffs}
            log.warning("censored_cutoffs_excluded", extra={"context": excluded})
            purchases.cache()
            returns.cache()
            first = True
            for split, dates in cutoffs.items():
                for cutoff in dates:
                    snapshot = build_features(purchases, returns, cutoff, config["engineering"]["active_window_days"])
                    labelled = attach_labels(snapshot, purchases, cutoff, end, horizon).withColumn("split", F.lit(split))
                    (labelled.write.format("delta").mode("overwrite" if first else "append")
                     .option("overwriteSchema", "true" if first else "false")
                     .partitionBy("split", "cutoff").save(paths["features"]))
                    first = False
                    log.info("snapshot_written", extra={"context": {"split": split, "cutoff": cutoff}})
            observations = spark.read.format("delta").load(paths["features"])
            splits = {}
            for row in observations.groupBy("split").agg(
                    F.count("*").alias("observations"), F.countDistinct("customer_id").alias("customers"),
                    F.sum("churn").alias("churned"), F.avg("churn").alias("churn_rate")).collect():
                splits[row.split] = {**row.asDict(), "cutoffs": cutoffs[row.split]}
            metric.update(splits=splits, censored_cutoffs_excluded=excluded,
                          rows=observations.count(), feature_columns=observations.columns)
            if observations.groupBy("customer_id", "cutoff").count().where("count != 1").count():
                raise ValueError("Duplicate customer/cutoff observations")
            purchases.unpersist()
            returns.unpersist()
        with measure(reports / "eda_metrics.json") as metric:
            metric["monthly"] = [r.asDict() for r in purchases.groupBy(
                F.date_format("invoice_date", "yyyy-MM").alias("month")).agg(
                    F.count("*").alias("rows"), F.sum(F.col("quantity") * F.col("unit_price")).alias("revenue"))
                .orderBy("month").collect()]
            metric["countries"] = [r.asDict() for r in purchases.groupBy("country").count().orderBy(F.desc("count")).limit(10).collect()]
            metric["raw_missing_by_sheet"] = [r.asDict() for r in bronze.groupBy("source_sheet").agg(
                F.count("*").alias("rows"), F.sum(F.col("Customer ID").isNull().cast("int")).alias("missing")).collect()]
            buckets = (purchases.withColumn("bucket", F.when(F.col("quantity") <= 10, "1-10")
                       .when(F.col("quantity") <= 100, "11-100").when(F.col("quantity") <= 1000, "101-1000")
                       .when(F.col("quantity") <= 10000, "1001-10000").otherwise(">10000")))
            metric["quantity_buckets"] = {r.bucket: r["count"] for r in buckets.groupBy("bucket").count().collect()}
            metric["cleaning"] = audit
            metric["splits"] = splits
        comparison_path = reports / "population_comparison_metrics.json"
        if comparison_path.exists():
            comparison = json.loads(comparison_path.read_text())
            comparison.update(after=splits, active_window_days=config["engineering"]["active_window_days"])
            save_json(comparison_path, comparison)
        write_quality_report(reports, audit, splits)
        log.info("step_b_complete", extra={"context": {"purchases": audit["purchase_rows"], "returns": audit["return_rows"], "splits": splits}})
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
