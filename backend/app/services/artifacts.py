import csv
from math import isfinite
from pathlib import Path
from fastapi import HTTPException
from app.schemas.artifacts import (
    AlgorithmRow,
    CategoricalDistributions,
    Comparison,
    CorrelationData,
    CurvePoint,
    CurveSeries,
    DatasetDetails,
    Evaluation,
    FeatureVsTarget,
    GlobalShapSummary,
    HistogramBin,
    ImportanceRow,
    ModelDetails,
    MutualInfoRow,
    SplitMetricRow,
    ThresholdRow,
)

ROOT = Path(__file__).resolve().parents[3]
ML = ROOT / "machine_learning"
DATA = ROOT / "data"
EVAL = DATA / "evaluation"
DATASET = DATA / "dataset"


def read(path, schema):
    try:
        return schema.model_validate_json(path.read_bytes(), strict=True)
    except (OSError, ValueError):
        raise HTTPException(503, "Artefak tidak tersedia atau tidak valid.") from None


def comparison():
    try:
        with (EVAL / "model_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
            baseline, final = csv.DictReader(stream, strict=True)
        if baseline[""] != "Baseline (threshold 0.5)" or final[""] != "Final":
            raise ValueError
        result = Comparison(baseline=baseline, final=final)
        if result.final != read(EVAL / "evaluation_metrics.json", Evaluation):
            raise ValueError
        return result
    except (OSError, KeyError, ValueError, csv.Error):
        raise HTTPException(503, "Perbandingan model tidak tersedia atau tidak konsisten.") from None


def _num(raw: str) -> float:
    val = float(raw)
    if not isfinite(val):
        raise ValueError("Non-finite value")
    return val


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def _sample_curve(path: Path, x_col: str, y_col: str, max_points: int = 220) -> CurveSeries:
    rows = _rows(path)
    total = len(rows)
    if total < 2:
        raise ValueError("Curve too short")
    step = max(1, (total - 1) // max_points)
    indices = list(range(0, total, step))
    if indices[-1] != total - 1:
        indices.append(total - 1)
    points = [CurvePoint(x=_num(rows[i][x_col]), y=_num(rows[i][y_col])) for i in indices]
    return CurveSeries(total_points=total, points=points)


def model_details(eval_dir: Path = EVAL) -> ModelDetails:
    try:
        algos = [
            AlgorithmRow(
                model=r["Model"],
                accuracy=_num(r["accuracy"]),
                precision=_num(r["precision"]),
                recall=_num(r["recall"]),
                f1=_num(r["f1"]),
                roc_auc=_num(r["roc_auc"]),
                ap=_num(r["ap"]),
                train_f1=_num(r["train_f1"]),
                gap_f1=_num(r["gap_f1"]),
            )
            for r in _rows(eval_dir / "algorithm_comparison.csv")
        ]
        importance = [
            ImportanceRow(feature=r["feature"], importance=_num(r["importance"]), std=_num(r["std"]))
            for r in _rows(eval_dir / "feature_importance.csv")
        ]
        thresholds = [
            ThresholdRow(
                model=r["Model"],
                threshold=_num(r["Threshold"]),
                accuracy=_num(r["Accuracy"]),
                precision=_num(r["Precision"]),
                recall=_num(r["Recall"]),
                f1=_num(r["F1-Score"]),
                roc_auc=_num(r["ROC-AUC"]),
                ap=_num(r["Average Precision"]),
            )
            for r in _rows(eval_dir / "threshold_analysis.csv")
        ]
        overfitting = [
            SplitMetricRow(
                split=r[""],
                accuracy=_num(r["Accuracy"]),
                precision=_num(r["Precision"]),
                recall=_num(r["Recall"]),
                f1=_num(r["F1-Score"]),
                roc_auc=_num(r["ROC-AUC"]),
                ap=_num(r["Average Precision"]),
            )
            for r in _rows(eval_dir / "overfitting_analysis.csv")
        ]
        global_shap = GlobalShapSummary.model_validate_json((eval_dir / "global_shap_summary.json").read_bytes(), strict=True)
        if any(not isfinite(f.mean_absolute_shap) for f in global_shap.features):
            raise ValueError("Non-finite global SHAP")
        return ModelDetails(
            roc_curve=_sample_curve(eval_dir / "roc_curve.csv", "fpr", "tpr"),
            pr_curve=_sample_curve(eval_dir / "pr_curve.csv", "recall", "precision"),
            algorithms=algos,
            feature_importance=importance,
            threshold_analysis=thresholds,
            overfitting=overfitting,
            global_shap=global_shap,
        )
    except (OSError, KeyError, ValueError, csv.Error):
        raise HTTPException(503, "Artefak detail evaluasi model tidak tersedia atau tidak valid.") from None


def dataset_details(model_service, dataset_dir: Path = DATASET) -> DatasetDetails:
    try:
        desc_rows = _rows(dataset_dir / "descriptive_statistics.csv")
        features = [k for k in desc_rows[0] if k != ""]
        descriptive: dict[str, dict[str, float | int | str]] = {f: {} for f in features}
        for row in desc_rows:
            stat = row[""]
            for f in features:
                raw = row[f]
                if raw == "":
                    continue
                if stat in ("top",):
                    descriptive[f][stat] = raw
                elif stat in ("count", "unique", "freq"):
                    descriptive[f][stat] = int(float(raw))
                else:
                    descriptive[f][stat] = _num(raw)

        distributions = {}
        for col in ("age", "bmi", "HbA1c_level", "blood_glucose_level"):
            distributions[col] = [
                HistogramBin(lower=_num(r["lower"]), upper=_num(r["upper"]), count=int(r["count"]))
                for r in _rows(dataset_dir / f"distribution_{col}.csv")
            ]

        corr_rows = _rows(dataset_dir / "correlation_matrix.csv")
        corr_features = [r[""] for r in corr_rows]
        if corr_features != [k for k in corr_rows[0] if k != ""]:
            raise ValueError("Correlation matrix mismatch")
        corr_matrix = [[_num(r[col]) for col in corr_features] for r in corr_rows]
        for row in corr_matrix:
            if any(v < -1.000001 or v > 1.000001 for v in row):
                raise ValueError("Correlation out of bounds")

        mi: list[MutualInfoRow] = []
        if model_service and getattr(model_service, "pipeline", None) is not None:
            selector = model_service.pipeline.steps[0][1]
            ranking = getattr(selector, "ranking_", None)
            if ranking is not None:
                mi = [
                    MutualInfoRow(feature=str(feat), score=_num(str(val)))
                    for feat, val in ranking.items()
                ]

        cat_dist = CategoricalDistributions.model_validate_json(
            (dataset_dir / "categorical_distributions.json").read_bytes(), strict=True
        )
        if cat_dist.total_cleaned != 96146:
            raise ValueError("Unexpected total_cleaned")
        for group in cat_dist.categories.values():
            if sum(group.counts.values()) != cat_dist.total_cleaned:
                raise ValueError("Categorical count sum mismatch")
            if any(not isfinite(v) or v < 0 for v in group.percentages.values()):
                raise ValueError("Invalid percentage")
            if abs(sum(group.percentages.values()) - 100.0) > 0.05:
                raise ValueError("Percentage sum mismatch")

        fvt = FeatureVsTarget.model_validate_json((dataset_dir / "feature_vs_target.json").read_bytes(), strict=True)
        for cls_key, expected_n in (("0", 87664), ("1", 8482)):
            for stats in fvt.numerical[cls_key].values():
                if stats.count != expected_n or not (isfinite(stats.mean) and isfinite(stats.median) and isfinite(stats.std)):
                    raise ValueError("Invalid feature vs target numerical stats")
        for group in fvt.categorical_positive_rate.values():
            if sum(item.count for item in group.values()) != 96146:
                raise ValueError("Categorical positive rate count mismatch")
            if any(not isfinite(item.positive_rate) for item in group.values()):
                raise ValueError("Invalid positive_rate")

        return DatasetDetails(
            descriptive=descriptive,
            distributions=distributions,
            correlation=CorrelationData(features=corr_features, matrix=corr_matrix),
            mutual_information=mi,
            categorical_distributions=cat_dist,
            feature_vs_target=fvt,
            availability={
                "mutual_information": len(mi) == 8,
                "global_shap": True,
                "categorical_full": True,
                "feature_vs_target": True,
            },
        )
    except (OSError, KeyError, ValueError, csv.Error):
        raise HTTPException(503, "Artefak detail dataset tidak tersedia atau tidak valid.") from None
