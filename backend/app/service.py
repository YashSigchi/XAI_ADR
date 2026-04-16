from __future__ import annotations

import base64
import io
import os
import pickle
import matplotlib
matplotlib.use("Agg")  # FIX 1: Must be set before any other matplotlib import
import matplotlib.pyplot as plt
import numpy as np
import torch
import itertools
from captum.attr import IntegratedGradients
from lime.lime_tabular import LimeTabularExplainer
from dataclasses import dataclass
from typing import Any

from .modeling import StableADRModel


@dataclass
class InputPayload:
    age_years: float
    weight_kg: float
    sex: str
    drugs: list[str]
    indications: list[str]
    suspect_drugs: list[str]


class ADRService:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data = self._load_step3()
        self.model = self._load_model()
        self._build_preprocessing()

    def _load_step3(self) -> dict[str, Any]:
        step3_path = os.environ.get("STEP3_PATH", "artifacts/step3_arrays.pkl")
        with open(step3_path, "rb") as f:
            return pickle.load(f)

    def _load_model(self) -> StableADRModel:
        model_path = os.environ.get("MODEL_PATH", "artifacts/best_model_stable.pt")
        drug2id = self.data["drug2id"]
        indi2id = self.data["indi2id"]
        n_labels = self.data["Y_reac"].shape[1]
        demo_dim = self.data["X_demo"].shape[1]
        model = StableADRModel(
            n_drugs=len(drug2id),
            n_indis=len(indi2id),
            demo_dim=demo_dim,
            n_labels=n_labels,
        ).to(self.device)
        state = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state)
        model.eval()
        return model

    def _build_preprocessing(self) -> None:
        self.drug2id = self.data["drug2id"]
        self.indi2id = self.data["indi2id"]
        self.top_reacs = self.data["top_reacs"]
        self.top_drugs = self.data["top_drugs"]
        self.top_indis = self.data["top_indis"]

        x_demo = np.asarray(self.data["X_demo"], dtype=np.float32)
        self.demo_dim = int(x_demo.shape[1])
        self.demo_mean = x_demo.mean(axis=0)
        self.demo_std = x_demo.std(axis=0) + 1e-8

        self.poly_scaler = self.data.get("poly_scaler", None)
        self.sex_order = self._infer_sex_order(x_demo)

    def _infer_sex_order(self, x_demo: np.ndarray) -> list[str]:
        if x_demo.shape[1] >= 6:
            return ["F", "M", "UNK"]
        return ["M", "F", "UNK"]

    def _sex_one_hot(self, sex: str) -> np.ndarray:
        sex = sex if sex in {"M", "F"} else "UNK"
        vec = np.zeros(3, dtype=np.float32)
        idx = self.sex_order.index(sex)
        vec[idx] = 1.0
        return vec

    def _num_drugs_scaled(self, n_drugs: int) -> float:
        if self.poly_scaler is not None:
            return float(self.poly_scaler.transform(np.array([[n_drugs]], dtype=np.float32))[0, 0])
        mean = float(self.demo_mean[-1])
        std = float(self.demo_std[-1])
        return (n_drugs - mean) / std

    def _preprocess_demo(self, payload: InputPayload) -> np.ndarray:
        if self.demo_dim != 6:
            raise ValueError(f"Expected demo dim 6, got {self.demo_dim}")
        raw_demo = np.concatenate(
            [
                np.array([payload.age_years, payload.weight_kg], dtype=np.float32),
                self._sex_one_hot(payload.sex),
                np.array([self._num_drugs_scaled(len(payload.drugs))], dtype=np.float32),
            ]
        )
        demo = raw_demo.copy()
        demo[0] = (demo[0] - self.demo_mean[0]) / self.demo_std[0]
        demo[1] = (demo[1] - self.demo_mean[1]) / self.demo_std[1]
        return demo.astype(np.float32)

    def _encode_list(self, names: list[str], vocab: dict[str, int]) -> list[int]:
        return [vocab[n] for n in names if n in vocab]

    def _prepare_tensors(self, payload: InputPayload) -> tuple[torch.Tensor, ...]:
        drug_ids = self._encode_list(payload.drugs, self.drug2id)
        indi_ids = self._encode_list(payload.indications, self.indi2id)
        demo = self._preprocess_demo(payload)

        if len(drug_ids) == 0:
            drug_flat = torch.zeros(1, dtype=torch.long, device=self.device)
            drug_off = torch.zeros(1, dtype=torch.long, device=self.device)
        else:
            drug_flat = torch.tensor(drug_ids, dtype=torch.long, device=self.device)
            drug_off = torch.tensor([0], dtype=torch.long, device=self.device)

        if len(indi_ids) == 0:
            indi_flat = torch.zeros(1, dtype=torch.long, device=self.device)
            indi_off = torch.zeros(1, dtype=torch.long, device=self.device)
        else:
            indi_flat = torch.tensor(indi_ids, dtype=torch.long, device=self.device)
            indi_off = torch.tensor([0], dtype=torch.long, device=self.device)

        demo_t = torch.tensor(demo[None, :], dtype=torch.float32, device=self.device)
        return drug_flat, drug_off, indi_flat, indi_off, demo_t

    def predict(self, payload: InputPayload, top_k: int = 10) -> dict[str, Any]:
        tensors = self._prepare_tensors(payload)
        with torch.no_grad():
            logits = self.model(*tensors)
            probs = torch.sigmoid(logits).detach().cpu().numpy()[0]

        top_idx = np.argsort(-probs)[:top_k]
        top = [
            {"reaction": self.top_reacs[i], "probability": float(probs[i])}
            for i in top_idx
        ]
        return {
            "top_predictions": top,
            "all_probabilities": {self.top_reacs[i]: float(probs[i]) for i in range(len(probs))},
        }

    def _demo_feature_names(self) -> list[str]:
        """
        Must match the exact ordering produced by `_preprocess_demo()` and the model's `demo` input.
        `_preprocess_demo()` returns:
          [age_years_scaled, weight_kg_scaled, sex_one_hot(3), num_drugs_scaled]
        """
        sex_names = [f"sex_{c}" for c in self.sex_order]
        return ["age_years_scaled", "weight_kg_scaled", *sex_names, "num_drugs_scaled"]

    def _predict_proba_demo_only(
        self,
        drug_ids: list[int],
        indi_ids: list[int],
        X_demo_samples: np.ndarray,
    ) -> np.ndarray:
        """
        Predict probabilities for all ADR labels while varying only the demo vector.
        Drugs/indications are fixed to the provided ids (the "report" context).
        """
        X_demo_samples = np.asarray(X_demo_samples, dtype=np.float32)
        batch_size = int(X_demo_samples.shape[0])

        demo_tensor = torch.from_numpy(X_demo_samples).to(self.device)

        if len(drug_ids) > 0:
            drug_flat = (
                torch.tensor(drug_ids, dtype=torch.long, device=self.device)
                .repeat(batch_size)
            )
            drug_off = torch.arange(
                0,
                batch_size * len(drug_ids),
                len(drug_ids),
                dtype=torch.long,
                device=self.device,
            )
        else:
            # Mirror `_prepare_tensors()` behavior: even "empty" bags use a single dummy index.
            drug_flat = torch.zeros(batch_size, dtype=torch.long, device=self.device)
            drug_off = torch.arange(0, batch_size, dtype=torch.long, device=self.device)

        if len(indi_ids) > 0:
            indi_flat = (
                torch.tensor(indi_ids, dtype=torch.long, device=self.device)
                .repeat(batch_size)
            )
            indi_off = torch.arange(
                0,
                batch_size * len(indi_ids),
                len(indi_ids),
                dtype=torch.long,
                device=self.device,
            )
        else:
            indi_flat = torch.zeros(batch_size, dtype=torch.long, device=self.device)
            indi_off = torch.arange(0, batch_size, dtype=torch.long, device=self.device)

        logits = self.model(drug_flat, drug_off, indi_flat, indi_off, demo_tensor)
        return torch.sigmoid(logits).detach().cpu().numpy()

    def explain_lime(self, payload: InputPayload, reaction_label: str) -> dict[str, Any]:
        """
        Notebook-aligned LIME:
          - `mode='regression'`
          - explain ONE reaction probability at a time
          - perturb ONLY the demo vector (drugs/indications fixed to the payload context)
        """
        target_idx = self.top_reacs.index(reaction_label)

        # Fixed "report" context
        drug_ids = self._encode_list(payload.drugs, self.drug2id)
        indi_ids = self._encode_list(payload.indications, self.indi2id)
        demo_x = self._preprocess_demo(payload)

        # Training data for LIME operates directly on demo vectors (same space as the model input)
        x_demo_all = np.asarray(self.data["X_demo"], dtype=np.float32)
        train_idx = np.asarray(self.data["train_idx"])
        X_train_demo_full = x_demo_all[train_idx]

        # Safety cap for runtime (not present in notebook, but prevents timeouts on large datasets)
        max_train_rows = 5000
        if X_train_demo_full.shape[0] > max_train_rows:
            rng = np.random.default_rng(42)
            choice = rng.choice(X_train_demo_full.shape[0], size=max_train_rows, replace=False)
            X_train_demo = X_train_demo_full[choice]
        else:
            X_train_demo = X_train_demo_full

        feature_names = self._demo_feature_names()
        explainer = LimeTabularExplainer(
            X_train_demo,
            feature_names=feature_names,
            mode="regression",
            discretize_continuous=True,
            random_state=42,
            verbose=False,
        )

        def predict_fn_lime_reg(X_demo_samples: np.ndarray) -> np.ndarray:
            # shape: (n_samples, n_labels) -> (n_samples,)
            return self._predict_proba_demo_only(drug_ids, indi_ids, X_demo_samples)[:, target_idx]

        exp = explainer.explain_instance(
            demo_x,
            predict_fn_lime_reg,
            num_features=len(feature_names),
        )
        pairs = exp.as_list()

        # FIX 1: Build the LIME figure manually using Agg instead of calling
        # exp.as_pyplot_figure(), which internally calls plt.figure() and
        # triggers the MacOS GUI backend crash on worker threads.
        fig, ax = plt.subplots(figsize=(10, 6))
        vals = [p[1] for p in pairs]
        labels_text = [p[0] for p in pairs]
        colors = ["green" if v > 0 else "red" for v in vals]
        ax.barh(range(len(vals)), vals, color=colors)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels_text, fontsize=8)
        ax.set_title(f"LIME Regression (demo-only): {reaction_label}")
        ax.axvline(0, color="black", linewidth=0.8)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        plt.close(fig)
        plot_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return {
            "method": "LIME Regression (demo-only)",
            "label": reaction_label,
            "weights": pairs,
            "plot_png_base64": plot_b64,
        }

    def explain_ig(self, payload: InputPayload, reaction_label: str) -> dict[str, Any]:
        """
        Notebook-aligned SHAP:
          - `shap.KernelExplainer(..., link="logit")`
          - explain demo-only contributions for ONE reaction label
          - keep the frontend contract: return demo_attributions + token_attributions
        """
        target_idx = self.top_reacs.index(reaction_label)

        # If `shap` isn't installed in the backend venv, don't crash the API.
        # The UI can then still render something meaningful (demo-only IG fallback).
        try:
            import shap  # local import so the server can start even if SHAP isn't installed yet
        except ModuleNotFoundError:
            drug_flat, drug_off, indi_flat, indi_off, demo = self._prepare_tensors(payload)

            def forward_demo(demo_input: torch.Tensor) -> torch.Tensor:
                batch = demo_input.shape[0]
                d = self.model.norm_drug(self.model.drug_emb(drug_flat, drug_off))  # [1, emb]
                i = self.model.norm_indi(self.model.indi_emb(indi_flat, indi_off))  # [1, emb]
                d = d.expand(batch, -1)  # [batch, emb]
                i = i.expand(batch, -1)  # [batch, emb]
                x = torch.cat([d, i, demo_input], dim=1)

                h = self.model.fc1(x)
                h = self.model.norm1(h)
                h = torch.nn.functional.relu(h)
                h = self.model.dropout1(h)

                h2 = self.model.fc2(h)
                h2 = self.model.norm2(h2)
                h2 = torch.nn.functional.relu(h2 + h)
                h2 = self.model.dropout2(h2)

                h3 = self.model.fc3(h2)
                h3 = self.model.norm3(h3)
                h3 = torch.nn.functional.relu(h3)
                h3 = self.model.dropout3(h3)

                return self.model.out(h3)[:, target_idx]

            ig = IntegratedGradients(forward_demo)
            baseline = torch.zeros_like(demo)
            attr_demo = ig.attribute(demo, baselines=baseline).detach().cpu().numpy()[0]

            demo_names = self._demo_feature_names()

            base_prob = self.predict(payload, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
            token_effects: list[dict[str, Any]] = []

            for d in payload.drugs:
                p2 = InputPayload(
                    payload.age_years,
                    payload.weight_kg,
                    payload.sex,
                    [x for x in payload.drugs if x != d],
                    payload.indications,
                    payload.suspect_drugs,
                )
                new_p = self.predict(p2, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
                token_effects.append({"feature": f"drug::{d}", "delta_if_removed": float(new_p - base_prob)})

            for ind in payload.indications:
                p2 = InputPayload(
                    payload.age_years,
                    payload.weight_kg,
                    payload.sex,
                    payload.drugs,
                    [x for x in payload.indications if x != ind],
                    payload.suspect_drugs,
                )
                new_p = self.predict(p2, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
                token_effects.append({"feature": f"indi::{ind}", "delta_if_removed": float(new_p - base_prob)})

            token_effects.sort(key=lambda x: abs(x["delta_if_removed"]), reverse=True)

            return {
                "method": "IG fallback (SHAP not installed)",
                "label": reaction_label,
                "demo_attributions": [{"feature": n, "attribution": float(v)} for n, v in zip(demo_names, attr_demo)],
                "token_attributions": token_effects[:20],
                "note": "Install SHAP in the backend venv to enable KernelExplainer plots.",
            }

        # Fixed "report" context
        drug_ids = self._encode_list(payload.drugs, self.drug2id)
        indi_ids = self._encode_list(payload.indications, self.indi2id)
        demo_x = self._preprocess_demo(payload)

        feature_names = self._demo_feature_names()

        # Background: random subset from training demo vectors
        x_demo_all = np.asarray(self.data["X_demo"], dtype=np.float32)
        train_idx = np.asarray(self.data["train_idx"])
        bg_size = min(200, len(train_idx))
        bg_sample = np.random.choice(train_idx, size=bg_size, replace=False)
        background = x_demo_all[bg_sample]

        def predict_fn_shap(X_demo_samples: np.ndarray) -> np.ndarray:
            # shape: (n_samples, n_labels) -> (n_samples,)
            return self._predict_proba_demo_only(drug_ids, indi_ids, X_demo_samples)[:, target_idx]

        explainer_shap = shap.KernelExplainer(predict_fn_shap, background, link="logit")
        shap_raw = explainer_shap.shap_values(demo_x.reshape(1, -1), nsamples=200)

        shap_arr = np.array(shap_raw)
        if shap_arr.ndim == 2 and shap_arr.shape[0] == 1 and shap_arr.shape[1] == self.demo_dim:
            shap_vec = shap_arr[0]
        elif shap_arr.ndim == 1 and shap_arr.shape[0] == self.demo_dim:
            shap_vec = shap_arr
        else:
            # Robust fallback: flatten and truncate
            shap_vec = shap_arr.reshape(-1)[: self.demo_dim]

        # Plot: SHAP (Kernel) demo-only bar chart
        abs_order = np.argsort(np.abs(shap_vec))[::-1]
        sorted_names = [feature_names[i] for i in abs_order]
        sorted_vals = shap_vec[abs_order]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(sorted_names[::-1], sorted_vals[::-1])
        ax.axvline(0, linewidth=1)
        ax.set_title(f"SHAP (Kernel) demo-only contributions\nReaction: {reaction_label}")
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        plot_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        # Token effects: keep existing leave-one-out deltas for drugs/indications
        base_prob = self.predict(payload, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
        token_effects: list[dict[str, Any]] = []

        for d in payload.drugs:
            p2 = InputPayload(
                payload.age_years,
                payload.weight_kg,
                payload.sex,
                [x for x in payload.drugs if x != d],
                payload.indications,
                payload.suspect_drugs,
            )
            new_p = self.predict(p2, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
            token_effects.append({"feature": f"drug::{d}", "delta_if_removed": float(new_p - base_prob)})

        for ind in payload.indications:
            p2 = InputPayload(
                payload.age_years,
                payload.weight_kg,
                payload.sex,
                payload.drugs,
                [x for x in payload.indications if x != ind],
                payload.suspect_drugs,
            )
            new_p = self.predict(p2, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
            token_effects.append({"feature": f"indi::{ind}", "delta_if_removed": float(new_p - base_prob)})

        token_effects.sort(key=lambda x: abs(x["delta_if_removed"]), reverse=True)

        return {
            "method": "SHAP Kernel (demo-only) + leave-one-out token attribution",
            "label": reaction_label,
            "demo_attributions": [{"feature": n, "attribution": float(v)} for n, v in zip(feature_names, shap_vec)],
            "token_attributions": token_effects[:20],
            "plot_png_base64": plot_b64,
            "note": "SHAP is computed for demographic vector only (drugs/indications fixed to the current payload).",
        }

    def counterfactual(self, payload: InputPayload, reaction_label: str, direction: str, max_edits: int, delta: float, threshold: float | None) -> dict[str, Any]:
        # Wrapper: use the improved counterfactual search (set-based + order-aware + numeric weight edits).
        return self.counterfactual_v2(payload, reaction_label, direction, max_edits, delta, threshold)

        base_prob = self.predict(payload, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]

        current = InputPayload(
            age_years=payload.age_years,
            weight_kg=payload.weight_kg,
            sex=payload.sex,
            drugs=list(payload.drugs),
            indications=list(payload.indications),
            suspect_drugs=list(payload.suspect_drugs),
        )
        edits = []
        target_reached = False

        for _ in range(max_edits):
            candidates = []
            for d in list(current.drugs):
                if current.suspect_drugs and d not in current.suspect_drugs:
                    continue
                p2 = InputPayload(current.age_years, current.weight_kg, current.sex,
                                  [x for x in current.drugs if x != d],
                                  current.indications, current.suspect_drugs)
                p2_prob = self.predict(p2, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
                candidates.append(("remove_drug", d, p2, p2_prob))

            # for i in list(current.indications):
            #     p2 = InputPayload(current.age_years, current.weight_kg, current.sex,
            #                       current.drugs,
            #                       [x for x in current.indications if x != i],
            #                       current.suspect_drugs)
            #     p2_prob = self.predict(p2, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
            #     candidates.append(("remove_indication", i, p2, p2_prob))

            for d in self.top_drugs[:30]:
                if d in current.drugs:
                    continue
                p2 = InputPayload(current.age_years, current.weight_kg, current.sex,
                                  current.drugs + [d], current.indications, current.suspect_drugs)
                p2_prob = self.predict(p2, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
                candidates.append(("add_drug", d, p2, p2_prob))

            # for i in self.top_indis[:30]:
            #     if i in current.indications:
            #         continue
            #     p2 = InputPayload(current.age_years, current.weight_kg, current.sex,
            #                       current.drugs, current.indications + [i], current.suspect_drugs)
            #     p2_prob = self.predict(p2, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
            #     candidates.append(("add_indication", i, p2, p2_prob))

            if not candidates:
                break

            if direction == "decrease":
                best = min(candidates, key=lambda x: x[3])
                improved = best[3] < self.predict(current, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
            else:
                best = max(candidates, key=lambda x: x[3])
                improved = best[3] > self.predict(current, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]

            if not improved:
                break

            action, name, current, new_prob = best
            edits.append({"action": action, "item": name, "new_probability": float(new_prob)})

            if direction == "decrease":
                if threshold is not None and new_prob <= threshold:
                    target_reached = True
                    break
                if base_prob - new_prob >= delta:
                    target_reached = True
                    break
            else:
                if threshold is not None and new_prob >= threshold:
                    target_reached = True
                    break
                if new_prob - base_prob >= delta:
                    target_reached = True
                    break

        final_prob = self.predict(current, top_k=len(self.top_reacs))["all_probabilities"][reaction_label]
        return {
            "label": reaction_label,
            "direction": direction,
            "base_probability": float(base_prob),
            "final_probability": float(final_prob),
            "edits": edits,
            "target_reached": target_reached,
            "constraints": {
                "immutable": ["age_years", "sex"],
                "max_edits": max_edits,
                "drug_vocab_limited": True,
            },
        }

    def counterfactual_v2(
        self,
        payload: InputPayload,
        reaction_label: str,
        direction: str,
        max_edits: int,
        delta: float,
        threshold: float | None,
    ) -> dict[str, Any]:
        """
        Improved counterfactuals:
        - tries removal/addition *sets* (combinations)
        - tries action *orders* (permutations) to get a better edit-by-edit timeline
        - supports numeric weight changes (no indication edits)
        - returns `final_drugs`, `final_indications`, and `final_weight_kg` explicitly
        """
        target_idx = self.top_reacs.index(reaction_label)

        # Cache model calls for speed.
        # Key uses sorted drug tokens because the model uses a bag-mean via EmbeddingBag.
        cache: dict[tuple[tuple[str, ...], float], float] = {}

        def prob_for_state(drugs: list[str], weight_kg: float) -> float:
            drugs_key = tuple(sorted(drugs))
            weight_key = round(float(weight_kg), 4)
            key = (drugs_key, weight_key)
            if key in cache:
                return cache[key]

            p = InputPayload(
                age_years=payload.age_years,
                weight_kg=float(weight_kg),
                sex=payload.sex,
                drugs=list(drugs),
                indications=list(payload.indications),
                suspect_drugs=list(payload.suspect_drugs),
            )
            drug_flat, drug_off, indi_flat, indi_off, demo_t = self._prepare_tensors(p)
            with torch.no_grad():
                logits = self.model(drug_flat, drug_off, indi_flat, indi_off, demo_t)
                probs = torch.sigmoid(logits).detach().cpu().numpy()[0]
            prob = float(probs[target_idx])
            cache[key] = prob
            return prob

        base_prob = prob_for_state(payload.drugs, payload.weight_kg)

        def is_target_met(prob: float) -> bool:
            if threshold is not None:
                return prob <= threshold if direction == "decrease" else prob >= threshold
            return (base_prob - prob) >= delta if direction == "decrease" else (prob - base_prob) >= delta

        def clamp_weight(w: float) -> float:
            return float(max(1.0, min(300.0, w)))

        base_weight = float(payload.weight_kg)
        weight_options: list[float] = []
        for pct in [0.02, 0.05, 0.10]:
            w2 = base_weight * (1.0 - pct) if direction == "decrease" else base_weight * (1.0 + pct)
            w2 = clamp_weight(w2)
            if abs(w2 - base_weight) > 1e-6:
                weight_options.append(w2)
        # Deduplicate with rounding
        seen_w: set[float] = set()
        weight_options = [w for w in weight_options if not (round(w, 4) in seen_w or seen_w.add(round(w, 4)))]

        current_drugs = list(payload.drugs)
        suspect_set = set(payload.suspect_drugs or [])

        removal_candidates: list[str] = []
        add_candidates: list[str] = []
        if direction == "decrease":
            removal_candidates = [d for d in current_drugs if (not suspect_set or d in suspect_set)]
        else:
            add_candidates = [d for d in self.top_drugs[:30] if d not in current_drugs]

        # Rank candidates to keep the combinations manageable.
        # - For decrease: keep the drugs whose removal lowers risk the most.
        # - For increase: keep the drugs whose addition raises risk the most.
        removal_cap = 8
        add_cap = 8
        if direction == "decrease" and removal_candidates:
            scored: list[tuple[float, str]] = []
            for d in removal_candidates:
                drugs2 = [x for x in current_drugs if x != d]
                scored.append((prob_for_state(drugs2, base_weight), d))
            scored.sort(key=lambda t: t[0])  # lowest prob first
            removal_candidates = [d for _, d in scored[: min(removal_cap, len(scored))]]

        if direction == "increase" and add_candidates:
            scored = []
            for d in add_candidates:
                drugs2 = current_drugs + [d]
                scored.append((prob_for_state(drugs2, base_weight), d))
            scored.sort(key=lambda t: t[0], reverse=True)  # highest prob first
            add_candidates = [d for _, d in scored[: min(add_cap, len(scored))]]

        # Nothing to edit
        if direction == "decrease" and not removal_candidates and not weight_options:
            final_prob = base_prob
            return {
                "label": reaction_label,
                "direction": direction,
                "base_probability": float(base_prob),
                "final_probability": float(final_prob),
                "edits": [],
                "target_reached": is_target_met(final_prob),
                "final_drugs": list(payload.drugs),
                "final_indications": list(payload.indications),
                "final_weight_kg": float(payload.weight_kg),
                "constraints": {
                    "immutable": ["age_years", "sex", "indications"],
                    "max_edits": max_edits,
                    "drug_vocab_limited": True,
                },
            }

        if direction == "increase" and not add_candidates and not weight_options:
            final_prob = base_prob
            return {
                "label": reaction_label,
                "direction": direction,
                "base_probability": float(base_prob),
                "final_probability": float(final_prob),
                "edits": [],
                "target_reached": is_target_met(final_prob),
                "final_drugs": list(payload.drugs),
                "final_indications": list(payload.indications),
                "final_weight_kg": float(payload.weight_kg),
                "constraints": {
                    "immutable": ["age_years", "sex", "indications"],
                    "max_edits": max_edits,
                    "drug_vocab_limited": True,
                },
            }

        def better_objective(p1: float, p2: float) -> bool:
            # True if p1 is strictly better than p2 for the chosen direction.
            return (p1 < p2) if direction == "decrease" else (p1 > p2)

        best_candidate: dict[str, Any] | None = None

        if direction == "decrease":
            for k_remove in range(0, min(max_edits, len(removal_candidates)) + 1):
                for removal_subset in itertools.combinations(removal_candidates, k_remove):
                    for w_target in [None] + weight_options:
                        n_actions = k_remove + (0 if w_target is None else 1)
                        if n_actions == 0 or n_actions > max_edits:
                            continue

                        actions: list[tuple[str, str | float]] = [("remove_drug", d) for d in removal_subset]
                        if w_target is not None:
                            actions.append(("change_weight", float(w_target)))

                        for perm in itertools.permutations(actions):
                            drugs_now = list(current_drugs)
                            weight_now = base_weight
                            edits: list[dict[str, Any]] = []

                            for action_type, val in perm:
                                if action_type == "remove_drug":
                                    d = str(val)
                                    drugs_now = [x for x in drugs_now if x != d]
                                    p_new = prob_for_state(drugs_now, weight_now)
                                    edits.append(
                                        {
                                            "action": "remove_drug",
                                            "item": d,
                                            "new_probability": float(p_new),
                                        }
                                    )
                                elif action_type == "change_weight":
                                    weight_now = float(val)
                                    p_new = prob_for_state(drugs_now, weight_now)
                                    edits.append(
                                        {
                                            "action": "change_weight",
                                            "item": "weight_kg",
                                            "new_weight_kg": float(weight_now),
                                            "new_probability": float(p_new),
                                        }
                                    )

                            final_prob = float(edits[-1]["new_probability"]) if edits else float(base_prob)
                            target_met = is_target_met(final_prob)

                            candidate = {
                                "final_probability": final_prob,
                                "edits": edits,
                                "target_met": target_met,
                                "final_drugs": drugs_now,
                                "final_weight_kg": float(weight_now),
                            }

                            if best_candidate is None:
                                best_candidate = candidate
                            else:
                                if candidate["target_met"] and not best_candidate["target_met"]:
                                    best_candidate = candidate
                                elif candidate["target_met"] == best_candidate["target_met"]:
                                    if better_objective(candidate["final_probability"], best_candidate["final_probability"]):
                                        best_candidate = candidate
                                    elif (
                                        candidate["final_probability"] == best_candidate["final_probability"]
                                        and len(candidate["edits"]) < len(best_candidate["edits"])
                                    ):
                                        best_candidate = candidate

        else:
            # direction == "increase"
            for k_add in range(0, min(max_edits, len(add_candidates)) + 1):
                for add_subset in itertools.combinations(add_candidates, k_add):
                    for w_target in [None] + weight_options:
                        n_actions = k_add + (0 if w_target is None else 1)
                        if n_actions == 0 or n_actions > max_edits:
                            continue

                        actions = [("add_drug", d) for d in add_subset]
                        if w_target is not None:
                            actions.append(("change_weight", float(w_target)))

                        for perm in itertools.permutations(actions):
                            drugs_now = list(current_drugs)
                            weight_now = base_weight
                            edits: list[dict[str, Any]] = []

                            for action_type, val in perm:
                                if action_type == "add_drug":
                                    d = str(val)
                                    if d not in drugs_now:
                                        drugs_now = drugs_now + [d]
                                    p_new = prob_for_state(drugs_now, weight_now)
                                    edits.append(
                                        {
                                            "action": "add_drug",
                                            "item": d,
                                            "new_probability": float(p_new),
                                        }
                                    )
                                elif action_type == "change_weight":
                                    weight_now = float(val)
                                    p_new = prob_for_state(drugs_now, weight_now)
                                    edits.append(
                                        {
                                            "action": "change_weight",
                                            "item": "weight_kg",
                                            "new_weight_kg": float(weight_now),
                                            "new_probability": float(p_new),
                                        }
                                    )

                            final_prob = float(edits[-1]["new_probability"]) if edits else float(base_prob)
                            target_met = is_target_met(final_prob)

                            candidate = {
                                "final_probability": final_prob,
                                "edits": edits,
                                "target_met": target_met,
                                "final_drugs": drugs_now,
                                "final_weight_kg": float(weight_now),
                            }

                            if best_candidate is None:
                                best_candidate = candidate
                            else:
                                if candidate["target_met"] and not best_candidate["target_met"]:
                                    best_candidate = candidate
                                elif candidate["target_met"] == best_candidate["target_met"]:
                                    if better_objective(candidate["final_probability"], best_candidate["final_probability"]):
                                        best_candidate = candidate
                                    elif (
                                        candidate["final_probability"] == best_candidate["final_probability"]
                                        and len(candidate["edits"]) < len(best_candidate["edits"])
                                    ):
                                        best_candidate = candidate

        if best_candidate is None:
            best_candidate = {
                "final_probability": float(base_prob),
                "edits": [],
                "target_met": is_target_met(base_prob),
                "final_drugs": list(payload.drugs),
                "final_weight_kg": float(payload.weight_kg),
            }

        return {
            "label": reaction_label,
            "direction": direction,
            "base_probability": float(base_prob),
            "final_probability": float(best_candidate["final_probability"]),
            "edits": list(best_candidate["edits"]),
            "target_reached": bool(best_candidate["target_met"]),
            "final_drugs": list(best_candidate["final_drugs"]),
            "final_indications": list(payload.indications),
            "final_weight_kg": float(best_candidate["final_weight_kg"]),
            "constraints": {
                "immutable": ["age_years", "sex", "indications"],
                "max_edits": max_edits,
                "drug_vocab_limited": True,
            },
        }