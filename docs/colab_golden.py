"""Run as a cell in Colab with the trusted original export in /content."""
import hashlib
import json
import platform
from pathlib import Path

import cloudpickle
import pandas as pd
import sklearn

folder = Path("/content")
blob = (folder / "diabetes_model.pkl").read_bytes()
metadata = (folder / "model_metadata.json").read_bytes()
digest = hashlib.sha256(blob).hexdigest()
if digest != "9da629f6d243f40edc6ea6a8eb6fcdbcb297133f99a764ae3be4e226a1711813":
    raise ValueError("Checksum model berbeda.")
if hashlib.sha256(metadata).hexdigest() != "825104f1f0c07ff7de487af3458b3cf74426b98b77dd21a13e910c79ac3983d3":
    raise ValueError("Checksum metadata berbeda.")
meta = json.loads(metadata)
pipeline = cloudpickle.loads(blob)
frame = pd.DataFrame([
    ["Female", 42, 0, 0, "never", 24, 5, 100],
    ["Male", 65, 1, 1, "current", 36, 9, 300],
    ["Other", 31, 0, 1, "No Info", 22.5, 5.8, 145],
    ["Female", 52, 1, 0, "former", 29, 6.5, 180],
    ["Male", 57, 0, 0, "ever", 31, 6.1, 155],
    ["Female", 47, 0, 0, "not current", 26, 6, 140],
], columns=meta["input_features"])
index = pipeline.classes_.tolist().index(1)
scores = pipeline.predict_proba(frame)[:, index].tolist()
cases = [{"input": row, "score": score, "prediction": int(score >= meta["threshold"])}
         for row, score in zip(frame.to_dict("records"), scores)]
result = dict(sha256=digest, threshold=meta["threshold"], model_version=meta["version"],
              python=platform.python_version(), sklearn=sklearn.__version__, cases=cases)
(folder / "colab_golden.json").write_text(json.dumps(result, indent=2, allow_nan=False))
