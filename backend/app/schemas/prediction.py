from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field

LIMIT = 100
Binary = Annotated[int, Field(ge=0, le=1)]


class Input(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    gender: str = Field(min_length=1)
    age: float = Field(gt=0, le=125, description="tahun")
    hypertension: Binary
    heart_disease: Binary
    smoking_history: str = Field(min_length=1)
    bmi: float = Field(gt=0, le=200, description="kg/m²")
    HbA1c_level: float = Field(gt=0, le=100, description="%")
    blood_glucose_level: float = Field(gt=0, le=2000, description="mg/dL")


Batch = Annotated[list[Input], Field(min_length=1, max_length=LIMIT)]
