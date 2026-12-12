from typing import Annotated, Literal
from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt

Ratio = Annotated[float, Field(ge=0, le=1)]


class Evaluation(BaseModel):
    Accuracy: Ratio
    Precision: Ratio
    Recall: Ratio
    f1: Ratio = Field(alias="F1-Score")
    auc: Ratio = Field(alias="ROC-AUC")
    ap: Ratio = Field(alias="Average Precision")


class Comparison(BaseModel):
    baseline: Evaluation
    final: Evaluation


class Matrix(BaseModel):
    TP: NonNegativeInt
    TN: NonNegativeInt
    FP: NonNegativeInt
    FN: NonNegativeInt
    specificity: Ratio
    false_negative_rate: Ratio


class Dataset(BaseModel):
    total_original: PositiveInt
    total_cleaned: PositiveInt
    duplicates_removed: NonNegativeInt
    features: PositiveInt
    class_distribution: dict[Literal["0", "1"], NonNegativeInt] = Field(min_length=2)
    train: PositiveInt
    validation: PositiveInt
    test: PositiveInt


class Metadata(BaseModel, extra="allow"):
    project: Literal["DiaPredict"]
    model: str = Field(min_length=1)
    version: str = Field(min_length=1)
    threshold: Ratio
    input_features: list[str] = Field(min_length=8, max_length=8)
    selected_features: list[str]
    parameters: dict = Field(min_length=1)
    python_version: str


class CurvePoint(BaseModel):
    x: Ratio
    y: Ratio


class CurveSeries(BaseModel):
    total_points: PositiveInt
    points: list[CurvePoint] = Field(min_length=2)


class AlgorithmRow(BaseModel):
    model: str = Field(min_length=1)
    accuracy: Ratio
    precision: Ratio
    recall: Ratio
    f1: Ratio
    roc_auc: Ratio
    ap: Ratio
    train_f1: Ratio
    gap_f1: float


class ImportanceRow(BaseModel):
    feature: str = Field(min_length=1)
    importance: float = Field(ge=0)
    std: float = Field(ge=0)


class ThresholdRow(BaseModel):
    model: str = Field(min_length=1)
    threshold: Ratio
    accuracy: Ratio
    precision: Ratio
    recall: Ratio
    f1: Ratio
    roc_auc: Ratio
    ap: Ratio


class SplitMetricRow(BaseModel):
    split: str = Field(min_length=1)
    accuracy: Ratio
    precision: Ratio
    recall: Ratio
    f1: Ratio
    roc_auc: Ratio
    ap: Ratio


class GlobalShapFeature(BaseModel):
    feature: str = Field(min_length=1)
    mean_absolute_shap: float = Field(ge=0)


class GlobalShapSummary(BaseModel):
    model: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    class_explained: Literal[1]
    output_space: str = Field(min_length=1)
    method: str = Field(min_length=1)
    feature_perturbation: str = Field(min_length=1)
    aggregation: str = Field(min_length=1)
    sample_size: PositiveInt
    random_state: int
    sampling: str = Field(min_length=1)
    source: str = Field(min_length=1)
    features: list[GlobalShapFeature] = Field(min_length=8, max_length=8)


class ModelDetails(BaseModel):
    roc_curve: CurveSeries
    pr_curve: CurveSeries
    algorithms: list[AlgorithmRow] = Field(min_length=1)
    feature_importance: list[ImportanceRow] = Field(min_length=8, max_length=8)
    threshold_analysis: list[ThresholdRow] = Field(min_length=1)
    overfitting: list[SplitMetricRow] = Field(min_length=3, max_length=3)
    global_shap: GlobalShapSummary


class HistogramBin(BaseModel):
    lower: float
    upper: float
    count: NonNegativeInt


class MutualInfoRow(BaseModel):
    feature: str = Field(min_length=1)
    score: float = Field(ge=0)


class CorrelationData(BaseModel):
    features: list[str] = Field(min_length=2)
    matrix: list[list[float]] = Field(min_length=2)


class CategoricalFeatureDist(BaseModel):
    counts: dict[str, NonNegativeInt] = Field(min_length=2)
    percentages: dict[str, float] = Field(min_length=2)


class CategoricalDistributions(BaseModel):
    total_cleaned: PositiveInt
    source: str = Field(min_length=1)
    categories: dict[str, CategoricalFeatureDist] = Field(min_length=4, max_length=4)


class NumericTargetStats(BaseModel):
    count: PositiveInt
    mean: float
    median: float
    std: float = Field(ge=0)


class CategoryPositiveRate(BaseModel):
    count: NonNegativeInt
    positive_rate: Ratio


class FeatureVsTarget(BaseModel):
    source: str = Field(min_length=1)
    target: Literal["diabetes"]
    numerical: dict[Literal["0", "1"], dict[str, NumericTargetStats]]
    categorical_positive_rate: dict[str, dict[str, CategoryPositiveRate]]


class DatasetDetails(BaseModel):
    descriptive: dict[str, dict[str, float | int | str]]
    distributions: dict[str, list[HistogramBin]]
    correlation: CorrelationData
    mutual_information: list[MutualInfoRow]
    categorical_distributions: CategoricalDistributions
    feature_vs_target: FeatureVsTarget
    availability: dict[str, bool]
