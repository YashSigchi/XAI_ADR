from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    age_years: float
    weight_kg: float
    sex: Literal["M", "F", "UNK"] = "UNK"
    drugs: list[str] = Field(default_factory=list)
    indications: list[str] = Field(default_factory=list)
    suspect_drugs: list[str] = Field(default_factory=list)
    top_k: int = 10


class ExplainRequest(PredictRequest):
    reaction_label: str


class CounterfactualRequest(ExplainRequest):
    direction: Literal["decrease", "increase"] = "decrease"
    max_edits: int = 2
    delta: float = 0.1
    threshold: float | None = None

