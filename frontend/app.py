from __future__ import annotations

import base64
from io import BytesIO

import pandas as pd
import requests
import streamlit as st
from PIL import Image


# ✅ MUST be the first Streamlit command
st.set_page_config(
    page_title="FAERS ADR XAI Dashboard",
    layout="wide"
)

st.title("Trustworthy Explainable AI for ADR Prediction")
st.caption(
    "FAERS multi-label ADR model with LIME, IG-style attribution, and constrained counterfactuals"
)


# Sidebar API config
API_BASE = st.sidebar.text_input(
    "API Base URL",
    value="http://localhost:8001"
)


# ---------------------------
# Load vocabulary from backend
# ---------------------------
@st.cache_data(show_spinner=False)
def get_vocab(api_base: str) -> dict:
    try:
        res = requests.get(
            f"{api_base}/vocab",
            timeout=60
        )
        res.raise_for_status()
        return res.json()

    except Exception as e:
        st.error(f"Failed to load vocab: {e}")
        return {
            "top_drugs": [],
            "top_indis": [],
            "top_reacs": [],
        }


vocab = get_vocab(API_BASE)

top_drugs = vocab["top_drugs"]
top_indis = vocab["top_indis"]
top_reacs = vocab["top_reacs"]


# ---------------------------
# Patient Info
# ---------------------------
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input(
        "Age (years)",
        min_value=0.0,
        max_value=120.0,
        value=45.0,
        step=1.0
    )

with col2:
    weight = st.number_input(
        "Weight (kg)",
        min_value=1.0,
        max_value=300.0,
        value=70.0,
        step=1.0
    )

with col3:
    sex = st.selectbox(
        "Sex",
        ["M", "F", "UNK"],
        index=0
    )


# ---------------------------
# Drug Selection
# ---------------------------
drugs = st.multiselect(
    "Drugs",
    options=top_drugs,
    default=top_drugs[:3]
)

suspect_drugs = st.multiselect(
    "Suspect drugs (PS/SS focus)",
    options=drugs,
    default=drugs[:1] if drugs else []
)

indis = st.multiselect(
    "Indications",
    options=top_indis,
    default=top_indis[:3]
)

st.write(
    f"Computed number of selected drugs: **{len(drugs)}**"
)


# ---------------------------
# Payload
# ---------------------------
payload = {
    "age_years": float(age),
    "weight_kg": float(weight),
    "sex": sex,
    "drugs": drugs,
    "indications": indis,
    "suspect_drugs": suspect_drugs,
}


# ---------------------------
# Prediction Button
# ---------------------------
if st.button(
    "Predict ADRs",
    type="primary"
):

    try:
        pred = requests.post(
            f"{API_BASE}/predict",
            json={**payload, "top_k": 10},
            timeout=120
        ).json()

        st.session_state["pred"] = pred

    except Exception as e:
        st.error(f"Prediction failed: {e}")


pred = st.session_state.get("pred")


# ---------------------------
# Show Predictions
# ---------------------------
if pred:

    st.subheader("Top Predicted ADRs")

    df = pd.DataFrame(
        pred["top_predictions"]
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    selected_reac = st.selectbox(
        "ADR label to explain",
        options=[
            x["reaction"]
            for x in pred["top_predictions"]
        ],
        index=0
    )


    tab1, tab2, tab3 = st.tabs([
        "LIME",
        "IG / SHAP-style",
        "Counterfactual"
    ])


    # ---------------------------
    # LIME
    # ---------------------------
    with tab1:

        if st.button("Run LIME explanation"):

            try:

                res = requests.post(
                    f"{API_BASE}/explain/lime",
                    json={
                        **payload,
                        "reaction_label": selected_reac
                    },
                    timeout=180
                ).json()

                st.markdown(
                    f"**Method:** {res['method']}"
                )

                st.write(
                    pd.DataFrame(
                        res["weights"],
                        columns=[
                            "feature_condition",
                            "weight"
                        ]
                    )
                )

                img = Image.open(
                    BytesIO(
                        base64.b64decode(
                            res["plot_png_base64"]
                        )
                    )
                )

                st.image(
                    img,
                    caption=f"LIME explanation for {selected_reac}",
                    use_container_width=True
                )

            except Exception as e:
                st.error(f"LIME failed: {e}")


    # ---------------------------
    # IG / SHAP
    # ---------------------------
    with tab2:

        if st.button(
            "Run IG / SHAP-style explanation"
        ):

            try:

                res = requests.post(
                    f"{API_BASE}/explain/ig_or_shap",
                    json={
                        **payload,
                        "reaction_label": selected_reac
                    },
                    timeout=180
                ).json()

                st.markdown(
                    f"**Method:** {res['method']}"
                )

                st.caption(
                    res.get("note", "")
                )

                st.write("Demo features")

                st.dataframe(
                    pd.DataFrame(
                        res["demo_attributions"]
                    ),
                    use_container_width=True
                )

                st.write(
                    "Drug/Indication token effects"
                )

                st.dataframe(
                    pd.DataFrame(
                        res["token_attributions"]
                    ),
                    use_container_width=True
                )

                plot_b64 = res.get("plot_png_base64")
                if plot_b64:
                    img = Image.open(
                        BytesIO(
                            base64.b64decode(
                                plot_b64
                            )
                        )
                    )
                    st.image(
                        img,
                        caption=f"SHAP (demo-only) for {selected_reac}",
                        use_container_width=True,
                    )

            except Exception as e:
                st.error(f"IG/SHAP failed: {e}")


    # ---------------------------
    # Counterfactual
    # ---------------------------
    with tab3:

        c1, c2, c3 = st.columns(3)

        with c1:
            direction = st.selectbox(
                "Goal direction",
                ["decrease", "increase"]
            )

        with c2:
            max_edits = st.slider(
                "Max edits",
                min_value=1,
                max_value=3,
                value=2
            )

        with c3:
            delta = st.slider(
                "Target probability change (delta)",
                min_value=0.01,
                max_value=0.5,
                value=0.1,
                step=0.01
            )

        threshold = st.number_input(
            "Optional threshold (set -1 to ignore)",
            min_value=-1.0,
            max_value=1.0,
            value=-1.0,
            step=0.01
        )

        if st.button(
            "Generate counterfactual"
        ):

            try:

                th = None if threshold < 0 else float(threshold)

                res = requests.post(
                    f"{API_BASE}/counterfactual",
                    json={
                        **payload,
                        "reaction_label": selected_reac,
                        "direction": direction,
                        "max_edits": max_edits,
                        "delta": float(delta),
                        "threshold": th,
                    },
                    timeout=180,
                ).json()

                st.markdown(
                    f"Base probability: **{res['base_probability']:.4f}**"
                )

                st.markdown(
                    f"Final probability: **{res['final_probability']:.4f}**"
                )

                base_prob = float(res["base_probability"])
                final_prob = float(res["final_probability"])
                edits = list(res.get("edits", []))
                direction_local = direction

                def fmt_pct(x: float) -> str:
                    return f"{x * 100.0:.1f}%"

                def dedupe_preserve_order(items: list[str]) -> list[str]:
                    seen = set()
                    out: list[str] = []
                    for it in items:
                        if it in seen:
                            continue
                        seen.add(it)
                        out.append(it)
                    return out

                def join_natural(items: list[str]) -> str:
                    if not items:
                        return ""
                    if len(items) == 1:
                        return items[0]
                    if len(items) == 2:
                        return f"{items[0]} and {items[1]}"
                    return f"{', '.join(items[:-1])}, and {items[-1]}"

                # Reconstruct "after edits" drugs list locally from the request payload.
                # (The backend currently edits drugs; indications edits are disabled in the backend.)
                def apply_edits_to_lists(
                    initial_drugs: list[str],
                    initial_indications: list[str],
                    initial_weight: float,
                    edits_in: list[dict[str, Any]],
                    step_k: int,
                ) -> tuple[list[str], list[str], float]:
                    drugs_now = list(initial_drugs)
                    indis_now = list(initial_indications)
                    weight_now = float(initial_weight)
                    for e in edits_in[:step_k]:
                        action = e.get("action")
                        item = e.get("item")
                        if not action or not item:
                            continue
                        if action == "remove_drug":
                            if item in drugs_now:
                                drugs_now.remove(item)
                        elif action == "add_drug":
                            if item not in drugs_now:
                                drugs_now.append(item)
                        elif action == "change_weight":
                            weight_now = float(e.get("new_weight_kg", weight_now))
                        elif action == "remove_indication":
                            if item in indis_now:
                                indis_now.remove(item)
                        elif action == "add_indication":
                            if item not in indis_now:
                                indis_now.append(item)
                    return drugs_now, indis_now, weight_now

                # Probability timeline across edits
                probs_by_step: list[float] = [base_prob] + [float(e["new_probability"]) for e in edits]

                st.markdown(
                    f"Target reached: **{res['target_reached']}**"
                )

                cA, cB, cC = st.columns(3)
                with cA:
                    st.metric("Original risk", fmt_pct(base_prob))
                with cB:
                    st.metric("New risk", fmt_pct(final_prob))
                with cC:
                    delta_pp = (final_prob - base_prob) * 100.0
                    delta_pp_str = f"{delta_pp:+.1f} pp"
                    st.metric(
                        "Change in risk",
                        delta_pp_str,
                        delta="Improved" if ((direction_local == "decrease" and delta_pp < 0) or (direction_local == "increase" and delta_pp > 0)) else "Worsened",
                    )

                st.divider()

                # Interactive inspection: show state after the first k edits
                step_k = st.slider(
                    "Inspect after how many edits?",
                    min_value=0,
                    max_value=len(edits),
                    value=len(edits),
                )
                prob_at_step = probs_by_step[step_k] if step_k < len(probs_by_step) else final_prob

                drugs_after, indis_after, weight_after = apply_edits_to_lists(
                    initial_drugs=payload["drugs"],
                    initial_indications=payload["indications"],
                    initial_weight=float(payload["weight_kg"]),
                    edits_in=edits,
                    step_k=step_k,
                )

                removed_from_original = [d for d in payload["drugs"] if d not in drugs_after]
                added_to_original = [d for d in drugs_after if d not in payload["drugs"]]

                st.markdown(f"Risk at inspected step: **{fmt_pct(prob_at_step)}**")

                # Probability trajectory visualization
                if len(edits) > 0:
                    chart_df = pd.DataFrame(
                        {"Risk (probability)": probs_by_step},
                        index=[f"step_{i}" for i in range(len(probs_by_step))],
                    )
                    st.line_chart(chart_df)
                else:
                    st.caption("No edits were applied by the counterfactual generator.")

                st.subheader("Input comparison (changed features highlighted)")
                left, right = st.columns(2)
                with left:
                    st.write("Before (original input)")
                    st.caption(f"Drugs: {', '.join(payload['drugs']) if payload['drugs'] else '(None)'}")
                    st.caption(f"Indications: {', '.join(payload['indications']) if payload['indications'] else '(None)'}")
                    st.caption(f"Weight: {float(payload['weight_kg']):.1f} kg")
                with right:
                    st.write(f"After (after {step_k} edits)")
                    st.caption(f"Drugs: {', '.join(drugs_after) if drugs_after else '(None)'}")
                    st.caption(f"Indications: {', '.join(indis_after) if indis_after else '(None)'}")
                    st.caption(f"Weight: {float(weight_after):.1f} kg")

                st.write("Changed drugs (relative to original):")
                c1, c2 = st.columns(2)
                with c1:
                    st.caption(f"Removed: {', '.join(removed_from_original) if removed_from_original else '(None)'}")
                with c2:
                    st.caption(f"Added: {', '.join(added_to_original) if added_to_original else '(None)'}")

                weight_delta = float(weight_after) - float(payload["weight_kg"])
                st.write("Changed numeric features:")
                st.caption(
                    f"Weight: {weight_delta:+.1f} kg"
                    if abs(weight_delta) > 1e-6
                    else "(No change)"
                )

                # Edit-by-edit table (probability change clearly shown)
                if edits:
                    rows = []
                    prev = base_prob
                    for i, e in enumerate(edits, start=1):
                        new_p = float(e["new_probability"])
                        action = e.get("action", "")
                        if action == "change_weight":
                            new_w = float(e.get("new_weight_kg", payload["weight_kg"]))
                            feature_text = f"weight_kg -> {new_w:.1f}kg"
                        else:
                            feature_text = e.get("item", "")
                        rows.append(
                            {
                                "Edit #": i,
                                "Action": action,
                                "Feature": feature_text,
                                "New probability": new_p,
                                "Δ vs previous (pp)": (new_p - prev) * 100.0,
                            }
                        )
                        prev = new_p
                    st.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True,
                    )

                # Human-readable explanation (your requested format)
                initial_drugs = list(payload["drugs"])
                initial_weight = float(payload["weight_kg"])
                initial_indications = list(payload["indications"])

                final_drugs = res.get("final_drugs", drugs_after)
                final_weight = float(res.get("final_weight_kg", initial_weight))
                final_indications = res.get("final_indications", indis_after)

                removed_final = dedupe_preserve_order([d for d in initial_drugs if d not in final_drugs])
                added_final = dedupe_preserve_order([d for d in final_drugs if d not in initial_drugs])

                weight_changed = abs(final_weight - initial_weight) > 1e-6
                weight_phrase = (
                    "reducing weight slightly"
                    if final_weight < initial_weight
                    else "increasing weight slightly"
                )

                change_phrase_parts: list[str] = []
                if removed_final:
                    change_phrase_parts.append(f"Removing {join_natural(removed_final)}")
                if added_final:
                    change_phrase_parts.append(f"Adding {join_natural(added_final)}")
                if initial_indications != final_indications:
                    removed_inds = dedupe_preserve_order(
                        [i for i in initial_indications if i not in final_indications]
                    )
                    added_inds = dedupe_preserve_order(
                        [i for i in final_indications if i not in initial_indications]
                    )
                    if removed_inds and added_inds:
                        change_phrase_parts.append(
                            f"Removing/replacing the indication(s) {join_natural(removed_inds)} with {join_natural(added_inds)}"
                        )
                    elif removed_inds:
                        change_phrase_parts.append(
                            f"Removing/replacing the indication(s) {join_natural(removed_inds)}"
                        )
                    elif added_inds:
                        change_phrase_parts.append(
                            f"Adding indication(s) {join_natural(added_inds)}"
                        )
                if weight_changed:
                    change_phrase_parts.append(
                        weight_phrase.capitalize() if not change_phrase_parts else weight_phrase
                    )

                change_phrase = (
                    " and ".join(change_phrase_parts)
                    if change_phrase_parts
                    else "make no meaningful changes"
                )

                risk_change_pp = (final_prob - base_prob) * 100.0
                risk_change_mag_pp = abs(risk_change_pp)

                has_change = bool(removed_final or added_final or weight_changed or initial_indications != final_indications)
                if not has_change or abs(risk_change_pp) < 1e-9:
                    human_effect_sentence = (
                        f"{change_phrase} may not meaningfully change the patient's risk of {selected_reac} "
                        f"(about {risk_change_mag_pp:.1f} percentage points)."
                    )
                else:
                    effect_word = "reduce" if risk_change_pp < 0 else "increase"
                    human_effect_sentence = (
                        f"{change_phrase} would {effect_word} the patient's risk of {selected_reac} "
                        f"by approximately {risk_change_mag_pp:.1f} percentage points."
                    )

                st.subheader("Human explanation")
                st.markdown(
                    f"**Original risk of {selected_reac}:** {fmt_pct(base_prob)}\n\n"
                    f"**Suggested change:** {change_phrase}\n\n"
                    f"**Result:** New risk of {selected_reac}: {fmt_pct(final_prob)}\n\n"
                    f"**Human Explanation:** {human_effect_sentence}"
                )

            except Exception as e:
                st.error(f"Counterfactual failed: {e}")