"""Local, positive-class Tree SHAP over the already verified pipeline."""
from math import fsum, isfinite
from threading import Lock
from time import perf_counter

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.services.model import verify

TOLERANCE = 1e-10
SPACE = "positive_class_probability"
METHOD = "SHAP TreeExplainer"
LABELS = {
    "gender": "Jenis kelamin",
    "age": "Usia",
    "hypertension": "Hipertensi",
    "heart_disease": "Penyakit jantung",
    "smoking_history": "Riwayat merokok",
    "bmi": "IMT",
    "HbA1c_level": "HbA1c",
    "blood_glucose_level": "Glukosa darah",
}


def mapping(pipeline):
    selector, prep, forest = pipeline.steps
    transformer = prep[1]
    verify(list(selector[1].selected_) == list(transformer.feature_names_in_))
    groups = {}
    for name, step, columns in transformer.transformers_:
        if not len(columns):
            continue
        verify(list(step.feature_names_in_) == list(columns))
        section = transformer.output_indices_[name]
        offset = section.start
        if isinstance(step, OneHotEncoder):
            verify(step.drop_idx_ is None and step.min_frequency is None and step.max_categories is None)
            widths = [len(values) for values in step.categories_]
        else:
            verify(isinstance(step, StandardScaler))
            widths = [1] * len(columns)
        for key, width in zip(columns, widths, strict=True):
            verify(key not in groups)
            groups[key] = list(range(offset, offset + width))
            offset += width
        verify(offset == section.stop)
    verify(set(groups) == set(LABELS))
    verify(sorted(i for cols in groups.values() for i in cols) == list(range(forest[1].n_features_in_)))
    return groups


def positive_values(values, index, width, classes):
    array = np.asarray(values, dtype=float)
    if array.shape == (classes, 1, width):  # list of one matrix per class
        vector = array[index, 0]
    elif array.shape == (1, width, classes):
        vector = array[0, :, index]
    elif array.shape == (1, classes, width):
        vector = array[0, index]
    else:
        raise ValueError("Dimensi SHAP tidak sesuai.")
    verify(np.isfinite(vector).all())
    return vector


class Explainer:
    def __init__(self, model):
        self.model = model
        self.lock = Lock()
        self.engine = None
        start = perf_counter()
        try:
            model.require_ready()
            import shap
            self.groups = mapping(model.pipeline)
            forest = model.pipeline[-1]
            self.index = list(forest.classes_).index(1)
            verify(self.index == model.positive)
            engine = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent",
                                        model_output="raw")
            verify(engine.model.tree_output == "probability")
            self.base = float(engine.expected_value[self.index])
            verify(isfinite(self.base) and 0 <= self.base <= 1)
            self.engine = engine
        except Exception:
            # Optional dependency or incompatible estimator must not disable prediction.
            self.engine = None
        self.init_ms = round((perf_counter() - start) * 1000, 3)

    def status(self):
        ready = self.engine is not None and self.model.status()["prediction_ready"]
        return dict(explanation_ready=ready, method=METHOD, initialization_ms=self.init_ms,
                    detail=None if ready else "Penjelasan SHAP belum tersedia. Periksa model dan dependensi SHAP.")

    def explain(self, row):
        start = perf_counter()
        self.model.require_ready()
        if self.engine is None:
            raise HTTPException(503, self.status()["detail"])
        if not self.lock.acquire(blocking=False):
            raise HTTPException(429, "Layanan penjelasan sedang digunakan. Coba lagi.")
        try:
            # Reuse category validation, reference warnings and the exact pipeline score.
            result = self.model.results([row])[0]
            inputs = row.model_dump()
            frame = pd.DataFrame([inputs], columns=self.model.meta.input_features)
            matrix = self.model.pipeline[:-1].transform(frame)
            raw = self.engine.shap_values(matrix, check_additivity=True)
            vector = positive_values(raw, self.index, matrix.shape[1], len(self.model.pipeline[-1].classes_))
            grouped = {key: fsum(vector[cols]) for key, cols in self.groups.items()}
            total = fsum(grouped.values())
            verify(abs(fsum(vector) - total) <= 1e-12)
            residual = self.base + total - result["score"]
            verify(isfinite(residual) and abs(residual) <= TOLERANCE)
            contributions = []
            for rank, (key, value) in enumerate(sorted(grouped.items(), key=lambda x: -abs(x[1])), 1):
                contributions.append(dict(feature=key, label=LABELS[key], input_value=inputs[key],
                                          shap_value=value, absolute_value=abs(value), rank=rank,
                                          direction="positif" if value > 0 else "negatif" if value < 0 else "nol"))
            return dict(model_version=self.model.meta.version, method=METHOD, explained_class=1,
                        output_space=SPACE, base_value=self.base, model_output=result["score"],
                        contributions=contributions, additivity_residual=residual,
                        warnings=result["warnings"], processing_ms=round((perf_counter() - start)*1000, 3))
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(500, "Penjelasan gagal dihitung atau tidak konsisten dengan skor model.") from None
        finally:
            self.lock.release()
