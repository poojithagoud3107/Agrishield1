"""Prediction service and business logic for Crop and Fertilizer Recommendation.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Author / Role: Senior ML Engineer & Academic Mentor

This service manages model loading from trusted paths, input validation against
physical boundary ranges, probabilistic inference, explainability generation,
and cross-dataset agronomic taxonomy mapping.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np

import config
from i18n import translate, translate_feature
from model.hidden_naive_bayes import HiddenNaiveBayes
from model.preprocessing import TabularPreprocessor


class PredictionService:
    """Encapsulates model artifacts and inference logic."""

    def __init__(self, model_dir: str = config.MODEL_DIR):
        self.model_dir = model_dir
        self.crop_model: Optional[HiddenNaiveBayes] = None
        self.crop_preprocessor: Optional[TabularPreprocessor] = None
        self.fertilizer_model: Optional[HiddenNaiveBayes] = None
        self.fertilizer_preprocessor: Optional[TabularPreprocessor] = None
        self._models_loaded = False

    def load_models(self) -> Tuple[bool, str]:
        """Loads serialized model and preprocessor artifacts from trusted directory."""
        crop_model_path = os.path.join(self.model_dir, "crop_hnb_model.joblib")
        crop_prep_path = os.path.join(self.model_dir, "crop_preprocessor.joblib")
        fert_model_path = os.path.join(self.model_dir, "fertilizer_hnb_model.joblib")
        fert_prep_path = os.path.join(self.model_dir, "fertilizer_preprocessor.joblib")

        missing = []
        for path in [crop_model_path, crop_prep_path, fert_model_path, fert_prep_path]:
            if not os.path.exists(path):
                missing.append(os.path.basename(path))

        if missing:
            msg = f"Model artifacts missing ({', '.join(missing)}). Please execute 'python -m model.train_model' first."
            return False, msg

        try:
            self.crop_model = HiddenNaiveBayes.load(crop_model_path)
            self.crop_preprocessor = joblib.load(crop_prep_path)
            self.fertilizer_model = HiddenNaiveBayes.load(fert_model_path)
            self.fertilizer_preprocessor = joblib.load(fert_prep_path)
            self._models_loaded = True
            return True, "Models successfully loaded."
        except Exception as e:
            return False, f"Failed to load model artifacts: {str(e)}"

    def ensure_models_loaded(self):
        """Ensures models are loaded prior to inference."""
        if not self._models_loaded:
            success, msg = self.load_models()
            if not success:
                raise RuntimeError(msg)

    def validate_crop_inputs(self, form_data: Dict[str, Any], lang: str = "en") -> Tuple[bool, Optional[str], Dict[str, float]]:
        """Strict server-side validation for crop recommendation inputs."""
        cleaned = {}
        required = ["n", "p", "k", "temperature", "humidity", "ph", "rainfall"]

        for key in required:
            field_label = key.upper() if lang == "en" else translate_feature(key, lang)
            val_raw = form_data.get(key)
            if val_raw is None or str(val_raw).strip() == "":
                return False, translate("err_required", lang, field=field_label), {}
            try:
                val = float(val_raw)
            except (ValueError, TypeError):
                return False, translate("err_invalid_num", lang, field=field_label, val=val_raw), {}

            bounds = config.FEATURE_RANGES[key]
            if val < bounds["min"] or val > bounds["max"]:
                bound_label = bounds["label"] if lang == "en" else translate_feature(key, lang)
                return (
                    False,
                    translate(
                        "err_out_of_range",
                        lang,
                        label=bound_label,
                        val=val,
                        unit=bounds["unit"],
                        min_v=bounds["min"],
                        max_v=bounds["max"],
                    ),
                    {}
                )
            cleaned[key] = val

        return True, None, cleaned

    def validate_fertilizer_inputs(self, form_data: Dict[str, Any]) -> Tuple[bool, Optional[str], Dict[str, Any]]:
        """Strict server-side validation for fertilizer recommendation inputs."""
        cleaned = {}
        numeric_keys = ["temperature", "humidity", "moisture", "n", "k", "p"]

        for key in numeric_keys:
            val_raw = form_data.get(key)
            if val_raw is None or str(val_raw).strip() == "":
                return False, f"Field '{key}' is required.", {}
            try:
                val = float(val_raw)
            except (ValueError, TypeError):
                return False, f"Invalid numeric value for '{key}': {val_raw}", {}

            bounds = config.FEATURE_RANGES[key]
            if val < bounds["min"] or val > bounds["max"]:
                return (
                    False,
                    f"{bounds['label']} value ({val} {bounds['unit']}) is outside permissible range [{bounds['min']}, {bounds['max']}].",
                    {}
                )
            cleaned[key] = val

        # Categorical features validation
        soil_type = str(form_data.get("soil_type", "")).strip()
        if soil_type not in config.SUPPORTED_SOIL_TYPES:
            return (
                False,
                f"Unsupported soil type '{soil_type}'. Supported: {', '.join(config.SUPPORTED_SOIL_TYPES)}.",
                {}
            )
        cleaned["soil_type"] = soil_type

        crop_type = str(form_data.get("crop_type", "")).strip()
        if crop_type not in config.SUPPORTED_FERTILIZER_CROPS:
            return (
                False,
                f"Unsupported crop type for fertilizer prediction: '{crop_type}'. Supported: {', '.join(config.SUPPORTED_FERTILIZER_CROPS)}.",
                {}
            )
        cleaned["crop_type"] = crop_type

        return True, None, cleaned

    def predict_crop(self, inputs: Dict[str, float]) -> Dict[str, Any]:
        """Runs crop prediction and generates log-likelihood explainability."""
        self.ensure_models_loaded()

        X_discrete = self.crop_preprocessor.transform_single(inputs)
        predicted_idx = int(self.crop_model.predict(X_discrete)[0])
        probabilities = self.crop_model.predict_proba(X_discrete)[0]
        predicted_crop = self.crop_preprocessor.classes_[predicted_idx]
        model_score = float(probabilities[predicted_idx])

        # Top 3 runner-ups
        top3_indices = np.argsort(probabilities)[::-1][:3]
        top3_predictions = [
            {"crop": self.crop_preprocessor.classes_[idx], "score": round(float(probabilities[idx]) * 100, 2)}
            for idx in top3_indices
        ]

        # Feature explainability
        explanation = self.crop_model.explain(
            X_discrete,
            feature_names=self.crop_preprocessor.feature_names
        )

        # Map to fertilizer crop taxonomy
        mapped_crop = config.CROP_TO_FERTILIZER_MAPPING.get(predicted_crop.lower(), None)

        return {
            "predicted_crop": predicted_crop,
            "model_score": round(model_score * 100, 2),
            "top3_recommendations": top3_predictions,
            "feature_log_contributions": explanation["feature_log_contributions"],
            "mapped_fertilizer_crop": mapped_crop,
            "is_fertilizer_crop_supported": mapped_crop is not None
        }

    def predict_fertilizer(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Runs fertilizer prediction and generates log-likelihood explainability."""
        self.ensure_models_loaded()

        X_discrete = self.fertilizer_preprocessor.transform_single(inputs)
        predicted_idx = int(self.fertilizer_model.predict(X_discrete)[0])
        probabilities = self.fertilizer_model.predict_proba(X_discrete)[0]
        predicted_fertilizer = self.fertilizer_preprocessor.classes_[predicted_idx]
        model_score = float(probabilities[predicted_idx])

        # Top 3 fertilizers
        top3_indices = np.argsort(probabilities)[::-1][:3]
        top3_predictions = [
            {"fertilizer": self.fertilizer_preprocessor.classes_[idx], "score": round(float(probabilities[idx]) * 100, 2)}
            for idx in top3_indices
        ]

        # Explainability
        explanation = self.fertilizer_model.explain(
            X_discrete,
            feature_names=self.fertilizer_preprocessor.feature_names
        )

        return {
            "predicted_fertilizer": predicted_fertilizer,
            "model_score": round(model_score * 100, 2),
            "top3_fertilizers": top3_predictions,
            "feature_log_contributions": explanation["feature_log_contributions"],
            "disclaimer": config.AGRONOMIC_DISCLAIMER
        }

    def get_evaluation_metrics(self) -> Optional[Dict[str, Any]]:
        """Reads exported evaluation metrics from disk."""
        metrics_file = os.path.join(self.model_dir, "metrics.json")
        if not os.path.exists(metrics_file):
            return None
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None


# Global service instance
predictor = PredictionService()
