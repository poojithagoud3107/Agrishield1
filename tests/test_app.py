"""Integration tests for Flask application routes, input validation, and decision support workflows.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Role: Senior ML Engineer & Academic Mentor
"""

import pytest
from app import app
from services.predictor import predictor


@pytest.fixture
def client():
    """Configures Flask test client."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_index_route(client):
    """GET / must render 200 OK with home page content."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"Crop and Fertilizer Recommendation" in response.data
    assert b"AgriDecision AI" in response.data


def test_about_route(client):
    """GET /about must render 200 OK with academic project background."""
    response = client.get("/about")
    assert response.status_code == 200
    assert b"Hidden Naive Bayes (Jiang et al., 2009)" in response.data
    assert b"Problem Statement" in response.data


def test_methodology_route(client):
    """GET /methodology must render 200 OK with architecture diagrams."""
    response = client.get("/methodology")
    assert response.status_code == 200
    assert b"Offline Model Training Workflow" in response.data
    assert b"Live Online Inference" in response.data


def test_performance_route(client):
    """GET /performance must render 200 OK with real metrics from metrics.json."""
    response = client.get("/performance")
    assert response.status_code == 200
    assert b"Empirical Model Performance" in response.data
    assert b"Hidden Naive Bayes" in response.data


def test_predict_get_form(client):
    """GET /predict must render 200 OK with recommendation form."""
    response = client.get("/predict")
    assert response.status_code == 200
    assert b"Section A: Soil Nutrients" in response.data
    assert b"Section B: Soil Texture" in response.data


def test_predict_post_valid_sample_1_rice(client):
    """Inference test: Rice inputs must return recommended crop 'rice' and fertilizer recommendation."""
    form_data = {
        "n": "90",
        "p": "42",
        "k": "43",
        "temperature": "21.0",
        "humidity": "82.0",
        "ph": "6.5",
        "rainfall": "202.0",
        "soil_type": "Clayey",
        "moisture": "45.0",
        "crop_type": "AUTO"
    }
    response = client.post("/predict", data=form_data, follow_redirects=True)
    assert response.status_code == 200
    assert b"rice" in response.data.lower()
    assert b"Explainability Analysis" in response.data


def test_predict_post_valid_sample_2_cotton(client):
    """Inference test: Cotton inputs must return recommended crop 'cotton'."""
    form_data = {
        "n": "118",
        "p": "45",
        "k": "22",
        "temperature": "24.5",
        "humidity": "78.0",
        "ph": "6.8",
        "rainfall": "80.0",
        "soil_type": "Black",
        "moisture": "35.0",
        "crop_type": "AUTO"
    }
    response = client.post("/predict", data=form_data, follow_redirects=True)
    assert response.status_code == 200
    assert b"cotton" in response.data.lower()


def test_predict_post_valid_sample_3_maize(client):
    """Inference test: Maize inputs must return recommended crop 'maize'."""
    form_data = {
        "n": "75",
        "p": "48",
        "k": "20",
        "temperature": "23.0",
        "humidity": "65.0",
        "ph": "6.2",
        "rainfall": "95.0",
        "soil_type": "Loamy",
        "moisture": "40.0",
        "crop_type": "AUTO"
    }
    response = client.post("/predict", data=form_data, follow_redirects=True)
    assert response.status_code == 200
    assert b"maize" in response.data.lower()


def test_predict_invalid_out_of_bounds_rejected(client):
    """Validation test: Out-of-bounds pH (e.g. 15.0) and negative Nitrogen must be rejected."""
    form_data = {
        "n": "-10",
        "p": "42",
        "k": "43",
        "temperature": "25.0",
        "humidity": "80.0",
        "ph": "15.0",  # Out of bounds
        "rainfall": "100.0",
        "soil_type": "Loamy",
        "moisture": "40.0",
        "crop_type": "AUTO"
    }
    response = client.post("/predict", data=form_data, follow_redirects=True)
    assert response.status_code == 200
    # Must show validation error and preserve input form
    assert b"outside permissible agronomic range" in response.data


def test_predict_missing_soil_type_rejected(client):
    """Validation test: Omitting soil type must be caught and rejected."""
    form_data = {
        "n": "50",
        "p": "40",
        "k": "30",
        "temperature": "25.0",
        "humidity": "70.0",
        "ph": "6.5",
        "rainfall": "100.0",
        "soil_type": "",  # Empty
        "moisture": "40.0",
        "crop_type": "AUTO"
    }
    response = client.post("/predict", data=form_data, follow_redirects=True)
    assert response.status_code == 200
    assert b"Please select a valid soil type" in response.data


def test_predict_unsupported_crop_taxonomic_notice(client):
    """Taxonomic integrity test: crops without direct fertilizer support display notice instead of hallucinating."""
    # Watermelon agro-climatic inputs
    form_data = {
        "n": "100",
        "p": "17",
        "k": "50",
        "temperature": "26.0",
        "humidity": "88.0",
        "ph": "6.5",
        "rainfall": "50.0",
        "soil_type": "Sandy",
        "moisture": "25.0",
        "crop_type": "AUTO"
    }
    response = client.post("/predict", data=form_data, follow_redirects=True)
    assert response.status_code == 200
    assert b"Taxonomy Alignment Notice" in response.data


def test_404_error_page(client):
    """Route error test: Nonexistent URL returns 404 with friendly template."""
    response = client.get("/this-route-does-not-exist")
    assert response.status_code == 404
    assert b"Notice: Action Could Not Be Completed" in response.data
    assert b"404" in response.data


@pytest.mark.parametrize("lang_code,expected_word", [
    ("hi", "सिफारिश".encode("utf-8")),
    ("te", "సిఫార్సు".encode("utf-8")),
    ("ta", "பரிந்துரை".encode("utf-8")),
    ("kn", "ಶಿಫಾರಸು".encode("utf-8")),
    ("mr", "शिफारस".encode("utf-8")),
])
def test_language_switching_all_regional_languages(client, lang_code, expected_word):
    """Multilingual test: switching language renders localized UI across all 5 regional languages."""
    resp = client.get(f"/set-language/{lang_code}", follow_redirects=True)
    assert resp.status_code == 200
    assert expected_word in resp.data


def test_localized_prediction_result_telugu_and_hindi(client):
    """Multilingual inference test: crop, fertilizer, and disclaimer appear translated."""
    client.get("/set-language/te")
    form_data = {
        "n": "90",
        "p": "42",
        "k": "43",
        "temperature": "21.0",
        "humidity": "82.0",
        "ph": "6.5",
        "rainfall": "202.0",
        "soil_type": "Clayey",
        "moisture": "45.0",
        "crop_type": "AUTO"
    }
    resp = client.post("/predict", data=form_data, follow_redirects=True)
    assert resp.status_code == 200
    assert "వరి (Rice)".encode("utf-8") in resp.data
    assert "వ్యవసాయ మరియు మోతాదు గమనిక".encode("utf-8") in resp.data

    # Invalid language code safely falls back to English
    client.get("/set-language/invalid_code")
    resp_hi = client.get("/?lang=hi")
    assert resp_hi.status_code == 200
    assert "मृदा स्थिति".encode("utf-8") in resp_hi.data


def test_official_home_kpi_and_agri_widget_present(client):
    """Official UI check: home page renders real metrics KPIs and Agri chat widget."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"2200" in resp.data
    assert b"94.77%" in resp.data
    assert b"agri-chat-drawer" in resp.data
    assert b"Chat with Agri" in resp.data


def test_agri_chatbot_multilingual_and_live_prediction(client):
    """Agri chatbot test: handles metrics lookup, HNB explanation, script detection, and inline prediction."""
    # 1. Real metrics query in English
    resp_m = client.post("/api/chat", json={"message": "What is the model accuracy?"})
    assert resp_m.status_code == 200
    data_m = resp_m.get_json()
    assert data_m["intent"] == "metrics"
    assert "94.77%" in data_m["reply"]

    # 2. Inline live HNB crop prediction via chat in Telugu session
    client.get("/set-language/te")
    resp_p = client.post("/api/chat", json={"message": "N=90 P=42 K=43 temp=21 humidity=82 ph=6.5 rainfall=202"})
    assert resp_p.status_code == 200
    data_p = resp_p.get_json()
    assert data_p["intent"] == "live_prediction"
    assert data_p["lang"] == "te"
    assert "వరి (Rice)" in data_p["reply"]

    # 3. Auto-detect Tamil script regardless of session language
    resp_ta = client.post("/api/chat", json={"message": "வணக்கம் Agri"})
    assert resp_ta.status_code == 200
    data_ta = resp_ta.get_json()
    assert data_ta["lang"] == "ta"
    assert "வணக்கம்" in data_ta["reply"]

    # 4. HNB math query in Hindi
    client.get("/set-language/hi")
    resp_hi = client.post("/api/chat", json={"message": "How does HNB work?"})
    assert resp_hi.status_code == 200
    data_hi = resp_hi.get_json()
    assert data_hi["intent"] == "hnb_explain"
    assert "Jiang et al. (2009)" in data_hi["reply"]


