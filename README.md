# FAERS ADR Multi-label Inference + XAI App

This project provides:
- FastAPI backend for ADR prediction using your trained FAERS multi-label PyTorch model.
- Streamlit frontend dashboard for prediction, LIME, IG-style explanation, and constrained counterfactuals.

## 1) Project Structure

- `backend/app/main.py` - FastAPI routes.
- `backend/app/modeling.py` - `StableADRModel` (aligned with notebook architecture).
- `backend/app/service.py` - artifact loading, preprocessing, inference, explainability, counterfactual search.
- `frontend/app.py` - Streamlit dashboard.
- `requirements.txt` - dependencies.

## 2) Place Artifacts

Create `artifacts/` in project root and copy:
- `best_model_stable.pt`
- `step3_arrays.pkl`

Default lookup paths:
- `artifacts/best_model_stable.pt`
- `artifacts/step3_arrays.pkl`

You can override with env vars:
- `MODEL_PATH=/absolute/path/best_model_stable.pt`
- `STEP3_PATH=/absolute/path/step3_arrays.pkl`

## 3) Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4) Run Backend

```bash
uvicorn backend.app.main:app --reload --port 8000
```

API endpoints:
- `GET /vocab`
- `POST /predict`
- `POST /explain/lime`
- `POST /explain/ig_or_shap`
- `POST /counterfactual`

## 5) Run Frontend

```bash
streamlit run frontend/app.py
```

By default frontend targets `http://localhost:8000` (editable in sidebar).

## 6) Notebook Alignment Notes

Implemented to match notebook structure:
- Model: dual `EmbeddingBag` (drugs, indications) + demographics vector + residual MLP (`LayerNorm`, `Dropout`, skip on `fc2`) + logits for 300 labels.
- Input shape: 6 demo dimensions expected by saved model (`age`, `weight`, sex one-hot, scaled `num_drugs`).
- Drugs/indications encoded through `drug2id` and `indi2id`.
- Empty bags are handled safely with dummy tensor input for `EmbeddingBag`.

Preprocessing caveat:
- If explicit scalers are saved inside `step3_arrays.pkl`, service uses them (for `num_drugs`).
- If not present, service falls back to stats inferred from saved `X_demo`.

## 7) Explainability Notes (Exact vs Approximate)

- **LIME**: implemented on a restricted interpretable feature space (demo features + selected/candidate drug and indication binary flags). This keeps runtime stable and local explanations readable.
- **IG/SHAP-style**: hybrid method:
  - Integrated Gradients for demographic vector (exact differentiable path for those features).
  - Leave-one-out token deltas for drug/indication contributions (faithful local approximation for sparse token sets).
- **Counterfactuals**: constrained greedy search with immutable fields (`age`, `sex`), vocab-limited edits, and max edit budget (1-3).

## 8) Optional Colab Use

In Colab, copy backend folder + artifacts, then run:

```bash
!pip install -r requirements.txt
!uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

For Streamlit in Colab, use a tunnel (for example, `cloudflared` or `ngrok`) if needed.
