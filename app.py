"""Flask Web Application for AI-Based Agricultural Decision Support System.

Academic Project: Crop and Fertilizer Recommendation Based on Soil Condition Using Machine Learning (Hidden Naive Bayes)
Author / Role: Senior ML Engineer & Academic Mentor
"""

import os
import sys
from urllib.parse import urlparse
from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for

import config
from i18n import (
    SUPPORTED_LANGUAGES,
    VALID_LANG_CODES,
    normalize_lang,
    translate,
    translate_crop,
    translate_feature,
    translate_fertilizer,
    translate_soil,
)
from services.agri_chatbot import agri_chatbot
from services.predictor import predictor

app = Flask(__name__)
app.config["SECRET_KEY"] = config.SECRET_KEY

# Attempt to load model artifacts at startup
_models_ready, _load_msg = predictor.load_models()
if not _models_ready:
    print(f"[STARTUP NOTICE] {_load_msg}")


def get_current_lang() -> str:
    """Resolves active language from query parameter or session, defaulting to English."""
    query_lang = request.args.get("lang")
    if query_lang and query_lang in VALID_LANG_CODES:
        session["lang"] = query_lang
        return query_lang
    return normalize_lang(session.get("lang", "en"))


@app.context_processor
def inject_i18n():
    """Injects translation helpers and active language state into all Jinja2 templates."""
    lang = get_current_lang()
    active_lang_obj = next((l for l in SUPPORTED_LANGUAGES if l["code"] == lang), SUPPORTED_LANGUAGES[0])
    return {
        "current_lang": lang,
        "active_language": active_lang_obj,
        "languages": SUPPORTED_LANGUAGES,
        "t": lambda key, **kw: translate(key, lang, **kw),
        "t_crop": lambda name: translate_crop(name, lang),
        "t_fert": lambda name: translate_fertilizer(name, lang),
        "t_soil": lambda name: translate_soil(name, lang),
        "t_feat": lambda name: translate_feature(name, lang),
    }


@app.route("/set-language/<lang_code>")
def set_language(lang_code):
    """Switches the user's preferred interface language and returns to previous local page."""
    if lang_code in VALID_LANG_CODES:
        session["lang"] = lang_code

    next_url = request.args.get("next")
    if next_url and next_url.startswith("/") and not next_url.startswith("//"):
        return redirect(next_url)

    if request.referrer:
        ref = urlparse(request.referrer)
        if not ref.netloc or ref.netloc == request.host:
            target = ref.path or "/"
            if ref.query:
                target = f"{target}?{ref.query}"
            return redirect(target)

    return redirect(url_for("index"))


@app.route("/")
def index():
    """Home landing page with official KPI dashboard and system overview."""
    metrics_data = predictor.get_evaluation_metrics()
    return render_template("index.html", metrics=metrics_data)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Handles crop and fertilizer recommendation input form and processing."""
    lang = get_current_lang()

    if request.method == "POST":
        # 1. Ensure model files are available
        models_ready, msg = predictor.load_models()
        if not models_ready:
            flash(f"Model service unavailable: {msg}", "danger")
            return redirect(url_for("predict"))

        # 2. Strict server-side validation for Crop Inputs (Section A)
        crop_valid, crop_err, clean_crop_inputs = predictor.validate_crop_inputs(request.form, lang=lang)
        if not crop_valid:
            flash(crop_err, "danger")
            return render_template(
                "predict.html",
                inputs=request.form,
                supported_soil_types=config.SUPPORTED_SOIL_TYPES,
                supported_fertilizer_crops=config.SUPPORTED_FERTILIZER_CROPS
            )

        # 3. Validation for Soil Texture & Moisture (Section B)
        moisture_raw = request.form.get("moisture")
        soil_type = request.form.get("soil_type", "").strip()
        crop_selection = request.form.get("crop_type", "AUTO").strip()

        if not soil_type or soil_type not in config.SUPPORTED_SOIL_TYPES:
            soil_list = ", ".join(translate_soil(s, lang) for s in config.SUPPORTED_SOIL_TYPES)
            flash(translate("err_invalid_soil", lang, soils=soil_list), "danger")
            return render_template(
                "predict.html",
                inputs=request.form,
                supported_soil_types=config.SUPPORTED_SOIL_TYPES,
                supported_fertilizer_crops=config.SUPPORTED_FERTILIZER_CROPS
            )

        try:
            moisture_val = float(moisture_raw)
            bounds = config.FEATURE_RANGES["moisture"]
            if moisture_val < bounds["min"] or moisture_val > bounds["max"]:
                flash(translate("err_moisture_range", lang, min_v=bounds["min"], max_v=bounds["max"]), "danger")
                return render_template(
                    "predict.html",
                    inputs=request.form,
                    supported_soil_types=config.SUPPORTED_SOIL_TYPES,
                    supported_fertilizer_crops=config.SUPPORTED_FERTILIZER_CROPS
                )
        except (ValueError, TypeError):
            flash(translate("err_invalid_moisture", lang), "danger")
            return render_template(
                "predict.html",
                inputs=request.form,
                supported_soil_types=config.SUPPORTED_SOIL_TYPES,
                supported_fertilizer_crops=config.SUPPORTED_FERTILIZER_CROPS
            )

        # 4. Execute Crop Recommendation (HNB)
        crop_result = predictor.predict_crop(clean_crop_inputs)

        # 5. Determine target crop for fertilizer model
        if crop_selection != "AUTO" and crop_selection in config.SUPPORTED_FERTILIZER_CROPS:
            target_crop_for_fert = crop_selection
        else:
            # Map automatically from predicted crop
            target_crop_for_fert = crop_result["mapped_fertilizer_crop"]

        # 6. Execute Fertilizer Recommendation (HNB) or trigger taxonomy notice
        fertilizer_result = {}
        if target_crop_for_fert:
            fert_inputs = {
                "temperature": clean_crop_inputs["temperature"],
                "humidity": clean_crop_inputs["humidity"],
                "moisture": moisture_val,
                "n": clean_crop_inputs["n"],
                "k": clean_crop_inputs["k"],
                "p": clean_crop_inputs["p"],
                "soil_type": soil_type,
                "crop_type": target_crop_for_fert
            }
            fertilizer_result = predictor.predict_fertilizer(fert_inputs)
            fertilizer_result["unsupported_crop"] = False
        else:
            # Transparently handle unmapped crops
            fertilizer_result = {
                "unsupported_crop": True,
                "disclaimer": translate("disclaimer_text", lang)
            }

        # Build combined user inputs dictionary for audit
        user_inputs_audit = dict(clean_crop_inputs)
        user_inputs_audit["soil_type"] = soil_type
        user_inputs_audit["moisture"] = moisture_val
        user_inputs_audit["crop_type"] = target_crop_for_fert or "Unmapped"

        return render_template(
            "result.html",
            crop_result=crop_result,
            fertilizer_result=fertilizer_result,
            target_crop_used=target_crop_for_fert,
            user_inputs=user_inputs_audit
        )

    # GET Request: render blank form with preset options
    return render_template(
        "predict.html",
        inputs={},
        supported_soil_types=config.SUPPORTED_SOIL_TYPES,
        supported_fertilizer_crops=config.SUPPORTED_FERTILIZER_CROPS
    )


@app.route("/performance")
def performance():
    """Displays empirical evaluation metrics loaded directly from metrics.json."""
    metrics_data = predictor.get_evaluation_metrics()
    return render_template("performance.html", metrics=metrics_data)


@app.route("/about")
def about():
    """Project background, objectives, and academic HNB formulation."""
    return render_template("about.html")


@app.route("/methodology")
def methodology():
    """System architecture, training workflows, and live inference pipeline."""
    return render_template("methodology.html")


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Multilingual conversational AI endpoint powered by Agri."""
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", ""))
    active_lang = get_current_lang()
    result = agri_chatbot.reply(message, active_lang=active_lang)
    return jsonify(result)


@app.errorhandler(404)
def not_found_error(error):
    return render_template("error.html", error_message="The requested resource or page was not found.", error_code=404), 404


@app.errorhandler(500)
def internal_error(error):
    return render_template("error.html", error_message="An internal processing error occurred while computing the recommendation.", error_code=500), 500


@app.errorhandler(Exception)
def unhandled_exception(error):
    # Log to server console only; do not leak stack traces to client browser
    print(f"[UNHANDLED EXCEPTION] {error}", file=sys.stderr)
    return render_template("error.html", error_message="A system processing error occurred. Please verify your inputs.", error_code="Error"), 500


if __name__ == "__main__":
    print("Starting Flask Agricultural Decision Support Server on http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)
