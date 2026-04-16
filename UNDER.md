# Project Integration Notes (ADR XAI Dashboard)

This document explains how the ADR Explainable AI dashboard is wired together end-to-end: how the Streamlit frontend calls the FastAPI backend, how the backend loads the model/data, and how each explanation method (LIME / IG or SHAP / Counterfactual) is produced and rendered.

## High-level architecture

- **Frontend:** Streamlit app (`frontend/app.py`)
  - Collects patient demographics + selected drugs/indications from the user
  - Calls backend REST endpoints for:
    - predictions (`/predict`)
    - LIME explanations (`/explain/lime`)
    - IG/SHAP-style explanations (`/explain/ig_or_shap`)
    - counterfactuals (`/counterfactual`)
  - Renders results (tables, charts, images, and natural-language text)

- **Backend:** FastAPI app (`backend/app/main.py`)
  - Exposes the endpoints above
  - Delegates all logic to `ADRService` (`backend/app/service.py`)
  - `ADRService` loads:
    - the FAERS-trained multi-label ADR model weights
    - the step-3 arrays (token vocab, demo features, label names, etc.)

## File-by-file responsibilities

### `frontend/app.py` (Streamlit UI)

Key responsibilities:

1. **Page + API configuration**
   - Sets Streamlit page config and UI title.
   - Reads the backend base URL from a sidebar input (`API_BASE`, default `http://localhost:8001`).

2. **Load vocabulary for dropdowns**
   - Calls `GET {API_BASE}/vocab`
   - Expects JSON fields:
     - `top_drugs`, `top_indis`, `top_reacs`

3. **Build user payload**
   - Collects:
     - `age_years`, `weight_kg`, `sex`
     - selected `drugs`, `indications`
     - `suspect_drugs` (subset used by attribution/counterfactual constraints)
   - Creates a `payload` dict with keys matching the backend schema.

4. **Prediction flow**
   - On “Predict ADRs”, calls:
     - `POST {API_BASE}/predict` with `payload` + `top_k`
   - Expects JSON:
     - `top_predictions`: list of `{reaction, probability}`
   - Renders:
     - a dataframe of top predictions
     - a selector `selected_reac` for which label to explain

5. **LIME tab (`/explain/lime`)**
   - On “Run LIME explanation”, calls:
     - `POST {API_BASE}/explain/lime`
   - Expects JSON fields:
     - `method`, `label`
     - `weights`: list of `(feature_condition, weight)`
     - `plot_png_base64`: PNG image encoded as base64
   - Renders:
     - weights dataframe
     - SHOWN PNG using `st.image(...)`

6. **IG/SHAP-style tab (`/explain/ig_or_shap`)**
   - On “Run IG / SHAP-style explanation”, calls:
     - `POST {API_BASE}/explain/ig_or_shap`
   - Expects JSON fields:
     - `method`, `label`, optional `note`
     - `demo_attributions`: list of `{feature, attribution}`
     - `token_attributions`: list of `{feature, delta_if_removed}`
     - `plot_png_base64`: base64 PNG (SHAP-style bar chart, or IG fallback if SHAP isn’t available)
   - Renders:
     - demo features attribution dataframe
     - token effects dataframe
     - SHAP/IG plot image

7. **Counterfactual tab (`/counterfactual`)**
   - On “Generate counterfactual”, calls:
     - `POST {API_BASE}/counterfactual`
   - Expects JSON fields (from backend `counterfactual_v2`):
     - `base_probability`, `final_probability`, `target_reached`
     - `edits`: list of edit steps
     - `final_drugs`, `final_indications`, `final_weight_kg`
   - UI enhancements:
     - interactive slider to “inspect after how many edits?”
     - probability trajectory chart
     - before/after comparison:
       - drugs list diff (removed/added)
       - weight before/after
     - edit-by-edit table (includes `change_weight` rows)
     - human-readable sentence explaining the risk change

### `backend/app/main.py` (FastAPI routing)

Key responsibilities:

- Creates `FastAPI(...)` app and enables permissive CORS.
- Instantiates a single service:
  - `svc = ADRService()`
- Defines endpoints and maps request bodies to service calls:
  - `GET /health` → `{status: ok}`
  - `GET /vocab` → vocab lists used by the frontend
  - `POST /predict` → `svc.predict(...)`
  - `POST /explain/lime` → `svc.explain_lime(...)`
  - `POST /explain/ig_or_shap` → `svc.explain_ig(...)`
  - `POST /counterfactual` → `svc.counterfactual(...)`

The FastAPI layer is intentionally thin: it just translates JSON request models (Pydantic) into service method calls.

### `backend/app/schemas.py` (request model definitions)

Key responsibilities:

- Defines the Pydantic models used by FastAPI to validate input.
- Important schemas:
  - `PredictRequest`:
    - `age_years`, `weight_kg`, `sex`
    - `drugs`, `indications`, `suspect_drugs`
    - `top_k`
  - `ExplainRequest` extends `PredictRequest` with `reaction_label`
  - `CounterfactualRequest` extends `ExplainRequest` with:
    - `direction` (`decrease` or `increase`)
    - `max_edits`, `delta`, `threshold`

These fields define the contract that `frontend/app.py` relies on.

### `backend/app/modeling.py` (neural model definition)

Key responsibilities:

- Implements the actual PyTorch network:
  - `StableADRModel`
- Uses:
  - `nn.EmbeddingBag` for drug/indication token aggregation
  - concatenation of:
    - drug embedding vector
    - indication embedding vector
    - demographic feature vector (demo)
  - multiple feed-forward layers and a final linear layer producing `n_labels` logits

### `backend/app/service.py` (core logic: load data/model + explain + counterfactual)

Key responsibilities:

#### 1. Load step-3 arrays and model weights

- `ADRService.__init__()`
  - loads `step3_arrays.pkl` (default path: `artifacts/step3_arrays.pkl`)
  - loads `best_model_stable.pt` (default path: `artifacts/best_model_stable.pt`)
  - prepares preprocessing statistics for demo features:
    - `demo_mean`, `demo_std`
    - sex one-hot mapping helper (`_sex_one_hot`)
    - polynomial scaler helper if present (`poly_scaler`)

#### 2. Prediction

- `predict(payload, top_k)`
  - converts `payload` into model-ready tensors:
    - `_prepare_tensors()` encodes:
      - drug token ids + offsets for EmbeddingBag
      - indication token ids + offsets for EmbeddingBag
      - demographic vector (age/weight scaled, sex one-hot, num_drugs scaled)
  - runs forward pass:
    - applies sigmoid to logits
  - returns:
    - `top_predictions`
    - `all_probabilities` mapping for all labels

#### 3. LIME explanation (`explain_lime`)

- Produces notebook-aligned LIME in **regression mode**:
  - `LimeTabularExplainer(... mode="regression", discretize_continuous=True)`
- Perturbs **only the demographic vector** (drugs/indications are fixed to the current payload context).
- Returns:
  - `weights` (feature contributions)
  - a base64 PNG plot (`plot_png_base64`)

#### 4. IG / SHAP-style explanation (`explain_ig`)

- If `shap` is available:
  - runs `shap.KernelExplainer(..., link="logit")`
  - perturbs demographic vector only
  - returns a base64 PNG plot of SHAP-style demo contributions
- If `shap` is not available:
  - returns a valid JSON response using **Captum Integrated Gradients** as a fallback
  - this prevents frontend crashes (no invalid JSON / 500 errors)
- In both cases:
  - keeps token effects using **leave-one-out** deltas for drugs/indications
  - returns:
    - `demo_attributions`
    - `token_attributions`
    - `plot_png_base64`

#### 5. Counterfactuals (`counterfactual` → `counterfactual_v2`)

- `counterfactual()` now delegates to `counterfactual_v2()` (the improved search).
- `counterfactual_v2()` performs:
  - **set-based search** via combinations of removals/additions (not just greedy single edit)
  - **order-aware timelines** via permutations (to create a realistic edit-by-edit sequence)
  - numeric **weight changes** are included as an optional edit action:
    - `change_weight` with candidate deltas (e.g., -2%, -5%, -10% for decrease)
  - indication edits are intentionally not generated by the current search (backend keeps `final_indications` unchanged)
- It returns explicit final state so the UI can reliably compare:
  - `final_drugs`
  - `final_indications`
  - `final_weight_kg`

## End-to-end integration flow (what happens when you click buttons)

### 1) “Predict ADRs”
1. Streamlit builds `payload`
2. Calls `POST /predict`
3. FastAPI validates via `PredictRequest` schema
4. `ADRService.predict()` encodes payload → model tensors → forward pass
5. Backend returns `top_predictions`
6. Streamlit renders the table and label dropdown

### 2) “Run LIME explanation”
1. Streamlit calls `POST /explain/lime`
2. Backend runs `ADRService.explain_lime()`
3. Backend returns LIME weights + `plot_png_base64`
4. Streamlit renders weights dataframe + the PNG image

### 3) “Run IG / SHAP-style explanation”
1. Streamlit calls `POST /explain/ig_or_shap`
2. Backend runs `ADRService.explain_ig()`
   - SHAP KernelExplainer if possible, else IG fallback
3. Backend returns:
   - `demo_attributions`, `token_attributions`, `plot_png_base64`
4. Streamlit renders demo/token tables + PNG plot

### 4) “Generate counterfactual”
1. Streamlit calls `POST /counterfactual` with:
   - `direction`, `max_edits`, `delta`, `threshold`, plus the payload
2. Backend runs `counterfactual_v2()`:
   - searches combinations + permutations
   - scores candidates using model probability for the chosen `reaction_label`
3. Backend returns:
   - `base_probability`, `final_probability`, `edits`
   - explicit `final_drugs`, `final_indications`, `final_weight_kg`
4. Streamlit:
   - shows before/after lists and weight
   - plots probability trajectory across edit steps
   - generates a natural-language sentence describing what changed and how risk changed

## Dependencies / requirements

Your `requirements.txt` includes:

- Core web stack: `fastapi`, `uvicorn`, `pydantic`
- Model stack: `torch`, `numpy`
- Explainability:
  - `lime`
  - `captum`
  - `shap` + `scipy` (needed for SHAP KernelExplainer)

If SHAP can’t be imported in the backend environment, the IG fallback ensures the API still responds with valid JSON.

