import csv
import hashlib
import json
from importlib.metadata import version

import cloudpickle
import numpy as np
import pandas as pd
from fastapi import HTTPException
from joblib import parallel_config
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from app.schemas.artifacts import Metadata
from app.schemas.prediction import Input, LIMIT
from app.services.artifacts import ROOT, ML, DATA

MANIFEST = ROOT / "docs/artifacts.csv"
# Anchor the Phase 01 inventory independently of files on disk.
MANIFEST_HASH = "4613b76c8b472c07d199e6d5b330f335dd0412cee45c5ac485d2fa2fa1a6ff17"
FILES = (ML / "diabetes_model.pkl", ML / "model_metadata.json",
         ML / "requirements_ml.txt", DATA / "dataset/descriptive_statistics.csv")
NOTICE = ("Prototipe akademik, bukan diagnosis medis. Skor model bukan probabilitas "
          "klinis terkalibrasi. Sensitivitas pengujian 68,87%. Model melewatkan "
          "528 dari 1.696 kasus positif. Hasil negatif tidak menyingkirkan kemungkinan diabetes.")


def classify(score, threshold):
    return int(score >= threshold)


def verify(condition):
    if not condition:
        raise ValueError("Kontrak model tidak sesuai.")


def verified_files():
    manifest = MANIFEST.read_bytes()
    verify(hashlib.sha256(manifest).hexdigest() == MANIFEST_HASH)
    hashes = {row["Destination"]: row["SHA256"]
              for row in csv.DictReader(manifest.decode().splitlines())}
    blobs = []
    for path in FILES:
        blob = path.read_bytes()
        verify(hashlib.sha256(blob).hexdigest().upper() == hashes[path.relative_to(ROOT).as_posix()])
        blobs.append(blob)
    return blobs


def signature():
    return [(s.st_size, s.st_mtime_ns) for s in (p.stat() for p in (*FILES, MANIFEST))]


class ModelService:
    def __init__(self):
        self.loaded = self.integrity = self.ready = False
        self.error = "Artefak model belum tersedia."
        try:
            self.snapshot = signature()
            self.error = "Integritas artefak tidak sesuai."
            blob, meta, requirements, stats = verified_files()
            self.integrity = True
            self.error = "Versi pustaka model tidak sesuai."
            for line in requirements.decode().splitlines():
                package, expected = line.split("==")
                verify(version(package) == expected)

            self.error = "Metadata model tidak valid."
            self.meta = Metadata.model_validate_json(meta, strict=True)
            verify(self.meta.threshold == 0.55 and self.meta.model == "RF tuned")
            verify(self.meta.input_features == list(Input.model_fields))
            bounds = {row[""]: row for row in csv.DictReader(stats.decode().splitlines())}
            self.ranges = {k: [float(bounds[t][k]) for t in ("min", "max")]
                           for k, field in Input.model_fields.items() if field.description}

            self.error = "Model gagal dimuat."
            self.pipeline = cloudpickle.loads(blob)
            self.loaded = True
            self.error = "Konfigurasi pipeline tidak sesuai dengan metadata."
            self.check_pipeline()
            self.error = "Uji inferensi awal gagal."
            probe = Input(gender="Female", age=42, hypertension=0, heart_disease=0,
                          smoking_history="never", bmi=24, HbA1c_level=5, blood_glucose_level=100)
            self.results([probe])
            self.error = None
            self.ready = True
        except Exception:
            # Expose only the failed stage, never exception details or health values.
            self.ready = False

    def check_pipeline(self):
        p, m = self.pipeline, self.meta
        verify(isinstance(p, Pipeline) and list(p.named_steps) == ["seleksi", "prep", "model"])
        verify(list(getattr(p, "feature_names_in_", m.input_features)) == m.input_features)
        verify(type(p[0]).__name__ == "MISelector" and list(p[0].selected_) == m.selected_features)
        verify(sorted(m.selected_features) == sorted(m.input_features))
        verify(list(p[1].feature_names_in_) == m.selected_features)
        verify(isinstance(p[2], RandomForestClassifier))
        verify(json.loads(json.dumps(p[2].get_params())) == m.parameters)
        verify(len(p[2].estimators_) == m.parameters["n_estimators"])
        classes = p.classes_.tolist()
        verify(classes == m.classes and sorted(classes) == [0, 1])
        self.positive = classes.index(1)
        encoder = p[1].named_transformers_["kategorikal"]
        self.categories = {k: values.tolist() for k, values in
                           zip(encoder.feature_names_in_, encoder.categories_, strict=True)}
        verify(set(self.categories) == {"gender", "smoking_history", "hypertension", "heart_disease"})
        verify(self.categories["hypertension"] == self.categories["heart_disease"] == [0, 1])

    def status(self):
        available = all(path.is_file() for path in FILES)
        if self.integrity:
            try:
                verify(self.snapshot == signature())
            except (OSError, ValueError):
                self.integrity = self.ready = False
                self.error = "Artefak berubah. Periksa integritas dan mulai ulang API."
        return dict(available=available, integrity_verified=self.integrity,
                    loaded=self.loaded, prediction_ready=self.ready, detail=self.error)

    def require_ready(self):
        if not self.status()["prediction_ready"]:
            raise HTTPException(503, self.error)

    def schema(self):
        self.require_ready()
        return dict(features=self.meta.input_features, categories=self.categories,
                    fields=Input.model_json_schema()["properties"], batch_limit=LIMIT,
                    reference_ranges=self.ranges, threshold=self.meta.threshold)

    def results(self, rows):
        records = [row.model_dump() for row in rows]
        for i, record in enumerate(records, 1):
            for key, allowed in self.categories.items():
                if record[key] not in allowed:
                    options = ", ".join(map(str, allowed))
                    raise HTTPException(422, f"Baris {i}, {key} harus salah satu dari {options}.")
        try:
            frame = pd.DataFrame(records, columns=self.meta.input_features)
            # Stable addition order across requests, without changing estimator parameters.
            with parallel_config(backend="sequential"):
                probabilities = self.pipeline.predict_proba(frame)
            verify(probabilities.shape == (len(rows), 2))
            verify(np.isfinite(probabilities).all() and (probabilities >= 0).all()
                   and (probabilities <= 1).all() and np.allclose(probabilities.sum(axis=1), 1))
            scores = probabilities[:, self.positive].tolist()
        except Exception:
            raise HTTPException(500, "Inferensi model gagal. Periksa layanan model.") from None

        output = []
        for record, score in zip(records, scores, strict=True):
            target = classify(score, self.meta.threshold)
            warnings = [f"{k} di luar rentang dataset referensi."
                        for k, (lo, hi) in self.ranges.items() if not lo <= record[k] <= hi]
            output.append(dict(prediction=target, score=score, warnings=warnings,
                               label="Terindikasi diabetes oleh model." if target else
                               "Tidak terindikasi diabetes oleh model."))
        return output
