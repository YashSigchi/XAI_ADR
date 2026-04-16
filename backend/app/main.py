from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .schemas import CounterfactualRequest, ExplainRequest, PredictRequest
from .service import ADRService, InputPayload

app = FastAPI(title="FAERS ADR Inference API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

svc = ADRService()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/vocab")
def vocab() -> dict:
    return {
        "top_drugs": svc.top_drugs,
        "top_indis": svc.top_indis,
        "top_reacs": svc.top_reacs,
    }


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    payload = InputPayload(**req.model_dump(exclude={"top_k"}))
    return svc.predict(payload, top_k=req.top_k)


@app.post("/explain/lime")
def explain_lime(req: ExplainRequest) -> dict:
    payload = InputPayload(**req.model_dump(exclude={"reaction_label", "top_k"}))
    return svc.explain_lime(payload, reaction_label=req.reaction_label)


@app.post("/explain/ig_or_shap")
def explain_ig(req: ExplainRequest) -> dict:
    payload = InputPayload(**req.model_dump(exclude={"reaction_label", "top_k"}))
    return svc.explain_ig(payload, reaction_label=req.reaction_label)


@app.post("/counterfactual")
def counterfactual(req: CounterfactualRequest) -> dict:
    payload = InputPayload(
        age_years=req.age_years,
        weight_kg=req.weight_kg,
        sex=req.sex,
        drugs=req.drugs,
        indications=req.indications,
        suspect_drugs=req.suspect_drugs,
    )
    return svc.counterfactual(
        payload=payload,
        reaction_label=req.reaction_label,
        direction=req.direction,
        max_edits=req.max_edits,
        delta=req.delta,
        threshold=req.threshold,
    )