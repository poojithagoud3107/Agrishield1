"""Agri: Personal Multilingual AI Agricultural Assistant.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Supports 6 languages (en, hi, te, ta, kn, mr) strictly offline, connected
directly to the live HNB inference engine and real empirical metrics.
"""

import re
from typing import Any, Dict, Optional

import config
from i18n import (
    normalize_lang,
    translate,
    translate_crop,
    translate_fertilizer,
    translate_soil,
)
from i18n.domain_terms import CROP_TRANSLATIONS
from services.predictor import predictor


def detect_script_language(text: str, active_lang: str = "en") -> str:
    """Infers language from Unicode script if non-Latin characters are used, else respects active_lang."""
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "te"
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "ta"
    if re.search(r"[\u0C80-\u0CFF]", text):
        return "kn"
    if re.search(r"[\u0900-\u097F]", text):
        # Devanagari is shared by Hindi and Marathi; respect active_lang if 'mr'
        return "mr" if active_lang == "mr" else "hi"
    return normalize_lang(active_lang)


def _extract_soil_params(text: str) -> Optional[Dict[str, str]]:
    """Extracts N, P, K, temperature, humidity, ph, rainfall from natural text if all 7 are provided."""
    patterns = {
        "n": r"\b(?:n|nitrogen)\s*[:=]\s*(-?\d+(?:\.\d+)?)",
        "p": r"\b(?:p|phosphorus|phosphorous)\s*[:=]\s*(-?\d+(?:\.\d+)?)",
        "k": r"\b(?:k|potassium)\s*[:=]\s*(-?\d+(?:\.\d+)?)",
        "temperature": r"\b(?:temp|temperature)\s*[:=]\s*(-?\d+(?:\.\d+)?)",
        "humidity": r"\b(?:hum|humidity)\s*[:=]\s*(-?\d+(?:\.\d+)?)",
        "ph": r"\b(?:ph)\s*[:=]\s*(-?\d+(?:\.\d+)?)",
        "rainfall": r"\b(?:rain|rainfall)\s*[:=]\s*(-?\d+(?:\.\d+)?)",
    }
    found: Dict[str, str] = {}
    low = text.lower()
    for key, pat in patterns.items():
        m = re.search(pat, low)
        if m:
            found[key] = m.group(1)

    if len(found) == 7:
        return found
    return None


def _match_crop_in_query(text: str) -> Optional[str]:
    """Checks if the user asked about any known crop (English or regional term)."""
    low = text.lower()
    for crop_key, translations in CROP_TRANSLATIONS.items():
        if re.search(rf"\b{re.escape(crop_key)}\b", low):
            return crop_key
        for lang_val in translations.values():
            # Strip parenthetical English tag e.g. 'వరి (Rice)' -> 'వరి'
            native_part = lang_val.split("(")[0].strip().lower()
            if native_part and native_part in low:
                return crop_key
    return None


class AgriChatbot:
    """Stateless multilingual conversational engine named Agri."""

    RESPONSES = {
        "greeting": {
            "en": "Hello! I am Agri, your personal multilingual AI assistant. I can predict crops from soil values (N=.. P=.. K=.. temp=.. humidity=.. ph=.. rainfall=..), explain Hidden Naive Bayes, share real model accuracy, or guide you on supported crops and fertilizers.",
            "hi": "नमस्ते! मैं Agri हूँ, आपकी व्यक्तिगत बहुभाषी AI कृषि सहायक। मैं मिट्टी के मानों से फसल का अनुमान लगा सकती हूँ, Hidden Naive Bayes समझा सकती हूँ, वास्तविक मॉडल सटीकता बता सकती हूँ और फसलों व उर्वरकों पर मार्गदर्शन दे सकती हूँ।",
            "te": "నమస్కారం! నేను Agri, మీ వ్యక్తిగత బహుభాషా AI వ్యవసాయ సహాయకుడిని. నేను నేల విలువల నుండి పంటలను అంచనా వేయగలను, Hidden Naive Bayes వివరించగలను, అసలైన మోడల్ ఖచ్చితత్వాన్ని చూపగలను మరియు పంటలు, ఎరువులపై మార్గదర్శకత్వం ఇవ్వగలను.",
            "ta": "வணக்கம்! நான் Agri, உங்கள் தனிப்பட்ட பன்மொழி AI வேளாண் உதவியாளர். மண் அளவுகளில் இருந்து பயிர்களைக் கணிக்கவும், Hidden Naive Bayes விளக்கவும், உண்மையான மாதிரி துல்லியத்தைப் பகிரவும், பயிர்கள் மற்றும் உரங்கள் குறித்து வழிகாட்டவும் என்னால் முடியும்.",
            "kn": "ನಮಸ್ಕಾರ! ನಾನು Agri, ನಿಮ್ಮ ವೈಯಕ್ತಿಕ ಬಹುಭಾಷಾ AI ಕೃಷಿ ಸಹಾಯಕ. ಮಣ್ಣಿನ ಮೌಲ್ಯಗಳಿಂದ ಬೆಳೆಗಳನ್ನು ಅಂದಾಜಿಸಬಹುದು, Hidden Naive Bayes ವಿವರಿಸಬಹುದು, ನೈಜ ಮಾದರಿ ನಿಖರತೆ ತಿಳಿಸಬಹುದು ಮತ್ತು ಬೆಳೆಗಳು ಹಾಗೂ ರಸಗೊಬ್ಬರಗಳ ಬಗ್ಗೆ ಮಾರ್ಗದರ್ಶನ ನೀಡಬಹುದು.",
            "mr": "नमस्कार! मी Agri आहे, तुमची वैयक्तिक बहुभाषिक AI कृषी सहाय्यक. मी मातीच्या मूल्यांवरून पिकांचा अंदाज लावू शकते, Hidden Naive Bayes समजावून सांगू शकते, वास्तविक मॉडेल अचूकता देऊ शकते आणि पिके व खतांबाबत मार्गदर्शन करू शकते.",
        },
        "hnb_explain": {
            "en": "This system uses Hidden Naive Bayes (HNB) based on Jiang et al. (2009, IEEE TKDE). Unlike standard Naive Bayes which assumes all soil features are independent, HNB builds a synthetic hidden parent A_hpi for each attribute A_i weighted by Conditional Mutual Information (CMI). It is a closed-form counting model with Laplace smoothing and quantile discretization—no EM iterations are required.",
            "hi": "यह प्रणाली Jiang et al. (2009) के Hidden Naive Bayes (HNB) पर आधारित है। साधारण Naive Bayes के विपरीत, HNB प्रत्येक विशेषता के लिए CMI-भारित 'हिडन पैरेंट' बनाता है ताकि N, P, K और मौसम की पारस्परिक निर्भरता को समझा जा सके। यह क्लोज्ड-फॉर्म गणना मॉडल है (EM की आवश्यकता नहीं)।",
            "te": "ఈ వ్యవస్థ Jiang et al. (2009) ఆధారిత Hidden Naive Bayes (HNB) ఉపయోగిస్తుంది. సాధారణ Naive Bayes లా కాకుండా, HNB ప్రతి లక్షణానికి CMI-భారిత హిడెన్ పేరెంట్‌ను నిర్మించి N, P, K మరియు వాతావరణ సంబంధాలను లెక్కిస్తుంది. ఇది క్లోజ్డ్-ఫార్మ్ కౌంటింగ్ మోడల్ (EM అవసరం లేదు).",
            "ta": "இந்த அமைப்பு Jiang et al. (2009) அடிப்படையிலான Hidden Naive Bayes (HNB)-ஐப் பயன்படுத்துகிறது. சாதாரண Naive Bayes போலல்லாமல், HNB ஒவ்வொரு பண்புக்கும் CMI-எடையுள்ள மறைக்கப்பட்ட பெற்றோரை உருவாக்கி N, P, K மற்றும் வானிலை சார்புகளைப் பிடிக்கிறது. இதற்கு EM தேவையில்லை.",
            "kn": "ಈ ವ್ಯವಸ್ಥೆಯು Jiang et al. (2009) ಆಧಾರಿತ Hidden Naive Bayes (HNB) ಅನ್ನು ಬಳಸುತ್ತದೆ. ಸಾಮಾನ್ಯ Naive Bayes ಗಿಂತ ಭಿನ್ನವಾಗಿ, HNB ಪ್ರತಿ ಗುಣಲಕ್ಷಣಕ್ಕೆ CMI-ತೂಕದ ಗುಪ್ತ ಪೋಷಕರನ್ನು ರಚಿಸಿ N, P, K ಮತ್ತು ಹವಾಮಾನದ ಪರಸ್ಪರ ಸಂಬಂಧಗಳನ್ನು ಸೆರೆಹಿಡಿಯುತ್ತದೆ.",
            "mr": "ही प्रणाली Jiang et al. (2009) आधारित Hidden Naive Bayes (HNB) वापरते. सामान्य Naive Bayes पेक्षा वेगळे, HNB प्रत्येक घटकासाठी CMI-भारित हिडन पॅरेंट तयार करून N, P, K आणि हवामानातील परस्परसंबंध समजून घेते. याला EM ची गरज नसते.",
        },
        "supported_list": {
            "en": "Supported Crop Model Classes (22): {crops}. Supported Soil Types (5): {soils}. Supported Languages (6): English, हिन्दी, తెలుగు, தமிழ், ಕನ್ನಡ, मराठी.",
            "hi": "समर्थित फसल वर्ग (22): {crops}। मिट्टी के प्रकार (5): {soils}। भाषाएं (6): English, हिन्दी, తెలుగు, தமிழ், ಕನ್ನಡ, मराठी।",
            "te": "మద్దతు ఉన్న పంట తరగతులు (22): {crops}. నేల రకాలు (5): {soils}. భాషలు (6): English, हिन्दी, తెలుగు, தமிழ், ಕನ್ನಡ, मराठी.",
            "ta": "ஆதரிக்கப்படும் பயிர் வகுப்புகள் (22): {crops}. மண் வகைகள் (5): {soils}. மொழிகள் (6): English, हिन्दी, తెలుగు, தமிழ், ಕನ್ನಡ, मराठी.",
            "kn": "ಬೆಂಬಲಿತ ಬೆಳೆ ವರ್ಗಗಳು (22): {crops}. ಮಣ್ಣಿನ ವಿಧಗಳು (5): {soils}. ಭಾಷೆಗಳು (6): English, हिन्दी, తెలుగు, தமிழ், ಕನ್ನಡ, मराठी.",
            "mr": "समर्थित पीक वर्ग (22): {crops}. मातीचे प्रकार (5): {soils}. भाषा (6): English, हिन्दी, తెలుగు, தமிழ், ಕನ್ನಡ, मराठी.",
        },
        "npk_ph_guide": {
            "en": "Soil Parameters Guide: Nitrogen (N: 0-200 kg/ha) supports leafy vegetative growth; Phosphorus (P: 0-200 kg/ha) aids root & flower development; Potassium (K: 0-300 kg/ha) strengthens disease resistance; Soil pH (2.0-12.0) governs nutrient availability; Moisture (0-100%) informs fertilizer matching. Remember: never apply chemical dosages without a local soil testing lab (STL) report.",
            "hi": "मिट्टी मापदंड मार्गदर्शिका: नाइट्रोजन (N: 0-200 kg/ha) पत्तियों की वृद्धि में मदद करता है; फास्फोरस (P: 0-200 kg/ha) जड़ों और फूलों के लिए आवश्यक है; पोटाश (K: 0-300 kg/ha) रोग प्रतिरोधक क्षमता बढ़ाता है; pH (2.0-12.0) पोषक तत्वों की उपलब्धता तय करता है। रासायनिक उर्वरक मात्रा हमेशा स्थानीय मृदा परीक्षण प्रयोगशाला (STL) से सत्यापित करें।",
            "te": "నేల పారామితుల మార్గదర్శి: నత్రజని (N: 0-200 kg/ha) ఆకు పెరుగుదలకు, భాస్వరం (P: 0-200 kg/ha) వేర్లు మరియు పూతకు, పొటాషియం (K: 0-300 kg/ha) రోగ నిరోధక శక్తికి తోడ్పడుతుంది. నేల pH (2.0-12.0) పోషకాల లభ్యతను నిర్ణయిస్తుంది. ఎరువుల మోతాదును ఎల్లప్పుడూ భూసార పరీక్ష కేంద్రం (STL) ద్వారా నిర్ధారించుకోండి.",
            "ta": "மண் அளவுகள் வழிகாட்டி: நைட்ரஜன் (N: 0-200 kg/ha) இலை வளர்ச்சிக்கும், பாஸ்பரஸ் (P: 0-200 kg/ha) வேர் வளர்ச்சிக்கும், பொட்டாசியம் (K: 0-300 kg/ha) நோய் எதிர்ப்பு சக்திக்கும் உதவுகின்றன. உர அளவுகளை உள்ளூர் மண் பரிசோதனை ஆய்வகம் (STL) மூலம் உறுதிப்படுத்தவும்.",
            "kn": "ಮಣ್ಣಿನ ಮೌಲ್ಯಗಳ ಮಾರ್ಗದರ್ಶಿ: ಸಾರಜನಕ (N: 0-200 kg/ha) ಎಲೆ ಬೆಳವಣಿಗೆಗೆ, ರಂಜಕ (P: 0-200 kg/ha) ಬೇರು ಬೆಳವಣಿಗೆಗೆ, ಪೊಟ್ಯಾಸಿಯಮ್ (K: 0-300 kg/ha) ರೋಗ ನಿರೋಧಕ ಶಕ್ತಿಗೆ ಸಹಾಯ ಮಾಡುತ್ತವೆ. ರಸಗೊಬ್ಬರ ಪ್ರಮಾಣವನ್ನು ಸ್ಥಳೀಯ ಮಣ್ಣು ಪರೀಕ್ಷಾ ಪ್ರಯೋಗಾಲಯದಿಂದ (STL) ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಿ.",
            "mr": "माती घटक मार्गदर्शक: नत्र (N: 0-200 kg/ha) पानांच्या वाढीसाठी, स्फुरद (P: 0-200 kg/ha) मुळांच्या वाढीसाठी, पालाश (K: 0-300 kg/ha) रोगप्रतिकारक शक्तीसाठी आवश्यक आहे. रासायनिक खतांचे प्रमाण नेहमी स्थानिक मृदा परीक्षण प्रयोगशाळेतून (STL) तपासून घ्या.",
        },
        "fertilizer_info": {
            "en": "The Fertilizer HNB model recommends across 7 classes: {ferts}. Note that the public fertilizer dataset has only 99 rows (5-Fold CV reported on Performance page), and only 10/22 crops align directly. {disclaimer}",
            "hi": "उर्वरक HNB मॉडल 7 वर्गों में से सिफारिश करता है: {ferts}। ध्यान दें कि सार्वजनिक उर्वरक डेटासेट में केवल 99 पंक्तियाँ हैं और 10/22 फसलें सीधे मेल खाती हैं। {disclaimer}",
            "te": "ఎరువుల HNB మోడల్ 7 రకాల ఎరువులను సిఫార్సు చేస్తుంది: {ferts}. ఎరువుల డేటాసెట్‌లో కేవలం 99 నమూనాలు మాత్రమే ఉన్నాయని మరియు 10/22 పంటలు మాత్రమే సరిపోలుతాయని గమనించండి. {disclaimer}",
            "ta": "உர HNB மாதிரி 7 வகைகளில் பரிந்துரைக்கிறது: {ferts}. உரத் தரவுத்தொகுப்பில் 99 மாதிரிகள் மட்டுமே உள்ளன மற்றும் 10/22 பயிர்கள் மட்டுமே பொருந்துகின்றன. {disclaimer}",
            "kn": "ರಸಗೊಬ್ಬರ HNB ಮಾದರಿಯು 7 ವರ್ಗಗಳಲ್ಲಿ ಶಿಫಾರಸು ಮಾಡುತ್ತದೆ: {ferts}. ರಸಗೊಬ್ಬರ ದತ್ತಾಂಶದಲ್ಲಿ ಕೇವಲ 99 ಸಾಲುಗಳಿವೆ ಮತ್ತು 10/22 ಬೆಳೆಗಳು ಮಾತ್ರ ಹೊಂದಾಣಿಕೆಯಾಗುತ್ತವೆ. {disclaimer}",
            "mr": "खत HNB मॉडेल 7 वर्गांमधून शिफारस करते: {ferts}. खत डेटासेटमध्ये फक्त 99 नोंदी आहेत आणि 10/22 पिके थेट जुळतात याची नोंद घ्या. {disclaimer}",
        },
        "metrics_template": {
            "en": "Real Evaluation (from metrics.json): Crop Recommendation (N=2,200, 80/20 split) — HNB Accuracy: {crop_hnb_acc}%, Macro F1: {crop_hnb_f1} | Baseline NB Accuracy: {crop_nb_acc}%. Fertilizer Recommendation (N=99, 5-Fold CV) — HNB Test Acc: {fert_hnb_acc}%, 5-Fold CV Mean: {fert_hnb_cv}% | Baseline NB Test: {fert_nb_acc}%, CV Mean: {fert_nb_cv}%.",
            "hi": "वास्तविक मूल्यांकन (metrics.json से): फसल सिफारिश (N=2,200) — HNB सटीकता: {crop_hnb_acc}%, Macro F1: {crop_hnb_f1} | NB सटीकता: {crop_nb_acc}%। उर्वरक सिफारिश (N=99) — HNB टेस्ट: {fert_hnb_acc}%, 5-Fold CV औसत: {fert_hnb_cv}% | NB टेस्ट: {fert_nb_acc}%, CV औसत: {fert_nb_cv}%।",
            "te": "వాస్తవ ఫలితాలు (metrics.json నుండి): పంట సిఫార్సు (N=2,200) — HNB ఖచ్చితత్వం: {crop_hnb_acc}%, Macro F1: {crop_hnb_f1} | NB ఖచ్చితత్వం: {crop_nb_acc}%. ఎరువుల సిఫార్సు (N=99) — HNB టెస్ట్: {fert_hnb_acc}%, 5-Fold CV సగటు: {fert_hnb_cv}% | NB టెస్ట్: {fert_nb_acc}%, CV సగటు: {fert_nb_cv}%.",
            "ta": "உண்மையான மதிப்பீடு (metrics.json): பயிர் பரிந்துரை (N=2,200) — HNB துல்லியம்: {crop_hnb_acc}%, Macro F1: {crop_hnb_f1} | NB துல்லியம்: {crop_nb_acc}%. உரப் பரிந்துரை (N=99) — HNB சோதனை: {fert_hnb_acc}%, 5-Fold CV: {fert_hnb_cv}% | NB சோதனை: {fert_nb_acc}%, CV: {fert_nb_cv}%.",
            "kn": "ನೈಜ ಮೌಲ್ಯಮಾಪನ (metrics.json): ಬೆಳೆ ಶಿಫಾರಸು (N=2,200) — HNB ನಿಖರತೆ: {crop_hnb_acc}%, Macro F1: {crop_hnb_f1} | NB ನಿಖರತೆ: {crop_nb_acc}%. ರಸಗೊಬ್ಬರ ಶಿಫಾರಸು (N=99) — HNB ಪರೀಕ್ಷೆ: {fert_hnb_acc}%, 5-Fold CV: {fert_hnb_cv}% | NB ಪರೀಕ್ಷೆ: {fert_nb_acc}%, CV: {fert_nb_cv}%.",
            "mr": "वास्तविक मूल्यांकन (metrics.json): पीक शिफारस (N=2,200) — HNB अचूकता: {crop_hnb_acc}%, Macro F1: {crop_hnb_f1} | NB अचूकता: {crop_nb_acc}%. खत शिफारस (N=99) — HNB चाचणी: {fert_hnb_acc}%, 5-Fold CV: {fert_hnb_cv}% | NB चाचणी: {fert_nb_acc}%, CV: {fert_nb_cv}%.",
        },
        "metrics_unavailable": {
            "en": "Evaluation metrics are currently unavailable. Please run 'python -m model.train_model' first.",
            "hi": "मूल्यांकन आंकड़े उपलब्ध नहीं हैं। कृपया पहले 'python -m model.train_model' चलाएं।",
            "te": "మూల్యాంకన గణాంకాలు అందుబాటులో లేవు. దయచేసి ముందుగా 'python -m model.train_model' రన్ చేయండి.",
            "ta": "மதிப்பீட்டு தரவு கிடைக்கவில்லை. முதலில் 'python -m model.train_model' இயக்கவும்.",
            "kn": "ಮೌಲ್ಯಮಾಪನ ಅಂಕಿಅಂಶಗಳು ಲಭ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ಮೊದಲು 'python -m model.train_model' ರನ್ ಮಾಡಿ.",
            "mr": "मूल्यांकन आकडेवारी उपलब्ध नाही. कृपया प्रथम 'python -m model.train_model' चालवा.",
        },
        "crop_mapped_msg": {
            "en": "{crop_label} is supported in our Crop Model and maps directly to '{fert_crop}' in the Fertilizer Model. Enter your soil values on the Recommend page for a tailored prediction.",
            "hi": "{crop_label} हमारे फसल मॉडल में समर्थित है और उर्वरक मॉडल में '{fert_crop}' से सीधे जुड़ा है। सटीक सुझाव के लिए सिफारिश पृष्ठ पर मिट्टी के मान दर्ज करें।",
            "te": "{crop_label} మా పంట మోడల్‌లో ఉంది మరియు ఎరువుల మోడల్‌లో '{fert_crop}' కు అనుసంధానించబడింది. ఖచ్చితమైన సిఫార్సు కోసం Recommend పేజీలో నేల విలువలు నమోదు చేయండి.",
            "ta": "{crop_label} எங்கள் பயிர் மாதிரியில் உள்ளது மற்றும் உர மாதிரியில் '{fert_crop}' உடன் இணைக்கப்பட்டுள்ளது. பரிந்துரை பக்கத்தில் மண் அளவுகளை உள்ளிடவும்.",
            "kn": "{crop_label} ನಮ್ಮ ಬೆಳೆ ಮಾದರಿಯಲ್ಲಿದೆ ಮತ್ತು ರಸಗೊಬ್ಬರ ಮಾದರಿಯಲ್ಲಿ '{fert_crop}' ಗೆ ನೇರವಾಗಿ ಸಂಪರ್ಕ ಹೊಂದಿದೆ. ಶಿಫಾರಸು ಪುಟದಲ್ಲಿ ಮಣ್ಣಿನ ಮೌಲ್ಯಗಳನ್ನು ನಮೂದಿಸಿ.",
            "mr": "{crop_label} आमच्या पीक मॉडेलमध्ये समर्थित आहे आणि खत मॉडेलमध्ये '{fert_crop}' शी थेट जोडलेले आहे. अचूक शिफारसीसाठी शिफारस पृष्ठावर मातीची मूल्ये भरा.",
        },
        "crop_unmapped_msg": {
            "en": "{crop_label} is supported by the Crop Recommendation model, but it is NOT present in the benchmark 99-row Fertilizer dataset. Per academic honesty, the system will show a Taxonomy Alignment Notice rather than guessing a fertilizer.",
            "hi": "{crop_label} फसल मॉडल में समर्थित है, लेकिन 99-पंक्तियों वाले उर्वरक डेटासेट में उपलब्ध नहीं है। इसलिए सिस्टम बिना आधार के उर्वरक का अनुमान नहीं लगाता।",
            "te": "{crop_label} పంట మోడల్‌లో ఉన్నప్పటికీ, 99 వరుసల ఎరువుల డేటాసెట్‌లో లేదు. కాబట్టి సిస్టమ్ ఊహాజనిత ఎరువును సూచించదు.",
            "ta": "{crop_label} பயிர் மாதிரியில் உள்ளது, ஆனால் 99-வரிசை உரத் தரவுத்தொகுப்பில் இல்லை. எனவே கணினி ஊகித்து உரம் சொல்லாது.",
            "kn": "{crop_label} ಬೆಳೆ ಮಾದರಿಯಲ್ಲಿದೆ, ಆದರೆ 99 ಸಾಲುಗಳ ರಸಗೊಬ್ಬರ ದತ್ತಾಂಶದಲ್ಲಿ ಇಲ್ಲ. ಆದ್ದರಿಂದ ವ್ಯವಸ್ಥೆಯು ಕಾಲ್ಪನಿಕ ರಸಗೊಬ್ಬರವನ್ನು ಸೂಚಿಸುವುದಿಲ್ಲ.",
            "mr": "{crop_label} पीक मॉडेलमध्ये समर्थित आहे, परंतु 99 नोंदींच्या खत डेटासेटमध्ये उपलब्ध नाही. त्यामुळे प्रणाली अंदाजे खत सुचवत नाही.",
        },
        "chat_pred_success": {
            "en": "Live HNB Crop Prediction: {crop_label} (Normalized Model Score: {score}%). {mapping_note}",
            "hi": "लाइव HNB फसल अनुमान: {crop_label} (मॉडल स्कोर: {score}%)। {mapping_note}",
            "te": "లైవ్ HNB పంట అంచనా: {crop_label} (మోడల్ స్కోరు: {score}%). {mapping_note}",
            "ta": "நேரடி HNB பயிர் கணிப்பு: {crop_label} (மாதிரி மதிப்பெண்: {score}%). {mapping_note}",
            "kn": "ಲೈವ್ HNB ಬೆಳೆ ಅಂದಾಜು: {crop_label} (ಮಾದರಿ ಸ್ಕೋರ್: {score}%). {mapping_note}",
            "mr": "लाइव्ह HNB पीक अंदाज: {crop_label} (मॉडेल गुण: {score}%). {mapping_note}",
        },
        "fallback": {
            "en": "I am Agri! You can ask me: (1) 'What is the model accuracy?', (2) 'How does Hidden Naive Bayes work?', (3) 'Which crops and soils are supported?', (4) 'Explain NPK and pH', or (5) send soil readings like 'N=90 P=42 K=43 temp=21 humidity=82 ph=6.5 rainfall=202' for an instant HNB prediction.",
            "hi": "मैं Agri हूँ! आप मुझसे पूछ सकते हैं: (1) 'मॉडल की सटीकता क्या है?', (2) 'Hidden Naive Bayes कैसे काम करता है?', (3) 'कौन सी फसलें समर्थित हैं?', (4) 'NPK और pH समझाएं', या (5) तुरंत अनुमान के लिए मिट्टी के मान भेजें (जैसे N=90 P=42 K=43 temp=21 humidity=82 ph=6.5 rainfall=202)।",
            "te": "నేను Agri! మీరు నన్ను అడగవచ్చు: (1) 'మోడల్ ఖచ్చితత్వం ఎంత?', (2) 'Hidden Naive Bayes ఎలా పనిచేస్తుంది?', (3) 'ఏ పంటలకు మద్దతు ఉంది?', (4) 'NPK మరియు pH గురించి చెప్పండి', లేదా (5) తక్షణ అంచనా కోసం 'N=90 P=42 K=43 temp=21 humidity=82 ph=6.5 rainfall=202' అని పంపండి.",
            "ta": "நான் Agri! நீங்கள் என்னிடம் கேட்கலாம்: (1) 'மாதிரி துல்லியம் என்ன?', (2) 'Hidden Naive Bayes எப்படி வேலை செய்கிறது?', (3) 'எந்தப் பயிர்கள் உள்ளன?', (4) 'NPK மற்றும் pH விளக்கு', அல்லது (5) உடனடி கணிப்புக்கு 'N=90 P=42 K=43 temp=21 humidity=82 ph=6.5 rainfall=202' என அனுப்புங்கள்.",
            "kn": "ನಾನು Agri! ನೀವು ನನ್ನನ್ನು ಕೇಳಬಹುದು: (1) 'ಮಾದರಿ ನಿಖರತೆ ಎಷ್ಟು?', (2) 'Hidden Naive Bayes ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ?', (3) 'ಯಾವ ಬೆಳೆಗಳು ಬೆಂಬಲಿತವಾಗಿವೆ?', (4) 'NPK ಮತ್ತು pH ವಿವರಿಸಿ', ಅಥವಾ (5) 'N=90 P=42 K=43 temp=21 humidity=82 ph=6.5 rainfall=202' ಕಳುಹಿಸಿ.",
            "mr": "मी Agri आहे! तुम्ही मला विचारू शकता: (1) 'मॉडेलची अचूकता किती आहे?', (2) 'Hidden Naive Bayes कसे कार्य करते?', (3) 'कोणती पिके समर्थित आहेत?', (4) 'NPK आणि pH समजावून सांगा', किंवा (5) त्वरित अंदाजासाठी 'N=90 P=42 K=43 temp=21 humidity=82 ph=6.5 rainfall=202' पाठवा.",
        },
    }

    def reply(self, message: str, active_lang: str = "en") -> Dict[str, Any]:
        """Processes a user message and returns Agri's localized response + detected language."""
        clean_msg = (message or "").strip()
        lang = detect_script_language(clean_msg, active_lang)

        if not clean_msg:
            return {"reply": self.RESPONSES["greeting"][lang], "lang": lang, "intent": "greeting"}

        low = clean_msg.lower()

        # 1. Inline live prediction if all 7 soil/climate readings are present
        soil_params = _extract_soil_params(clean_msg)
        if soil_params is not None:
            valid, err_msg, cleaned = predictor.validate_crop_inputs(soil_params, lang=lang)
            if not valid:
                return {"reply": err_msg or "Invalid input.", "lang": lang, "intent": "prediction_error"}
            try:
                res = predictor.predict_crop(cleaned)
                crop_key = res["predicted_crop"]
                crop_label = translate_crop(crop_key, lang)
                score = res["model_score"]
                mapped = res["mapped_fertilizer_crop"]
                if mapped:
                    note = self.RESPONSES["crop_mapped_msg"][lang].format(
                        crop_label=crop_label,
                        fert_crop=translate_crop(mapped, lang),
                    )
                else:
                    note = self.RESPONSES["crop_unmapped_msg"][lang].format(crop_label=crop_label)
                text = self.RESPONSES["chat_pred_success"][lang].format(
                    crop_label=crop_label,
                    score=score,
                    mapping_note=note,
                )
                return {"reply": text, "lang": lang, "intent": "live_prediction"}
            except Exception as exc:
                return {"reply": str(exc), "lang": lang, "intent": "prediction_error"}

        # 2. Accuracy / Performance / Metrics query (reads real metrics.json)
        if any(kw in low for kw in [
            "accuracy", "f1", "metric", "score", "performance", "precision", "recall", "baseline",
            "सटीक", "प्रदर्शन", "ఖచ్చిత", "పనితీరు", "துல்லிய", "செயல்திறன்", "ನಿಖರತೆ", "अचूकता", "कामगिरी"
        ]):
            metrics = predictor.get_evaluation_metrics()
            if not metrics:
                return {"reply": self.RESPONSES["metrics_unavailable"][lang], "lang": lang, "intent": "metrics"}
            crop_hnb = metrics["crop_recommendation"]["hnb"]["overall_metrics"]
            crop_nb = metrics["crop_recommendation"]["nb_baseline"]["overall_metrics"]
            fert_hnb = metrics["fertilizer_recommendation"]["hnb"]["overall_metrics"]
            fert_nb = metrics["fertilizer_recommendation"]["nb_baseline"]["overall_metrics"]
            fert_cv = metrics["fertilizer_recommendation"]["cross_validation"]
            text = self.RESPONSES["metrics_template"][lang].format(
                crop_hnb_acc=round(crop_hnb["accuracy"] * 100, 2),
                crop_hnb_f1=round(crop_hnb["macro_f1"], 4),
                crop_nb_acc=round(crop_nb["accuracy"] * 100, 2),
                fert_hnb_acc=round(fert_hnb["accuracy"] * 100, 2),
                fert_hnb_cv=round(fert_cv["hnb_mean_accuracy"] * 100, 2),
                fert_nb_acc=round(fert_nb["accuracy"] * 100, 2),
                fert_nb_cv=round(fert_cv["nb_mean_accuracy"] * 100, 2),
            )
            return {"reply": text, "lang": lang, "intent": "metrics"}

        # 3. Hidden Naive Bayes / Algorithm explanation
        if any(kw in low for kw in [
            "hnb", "hidden naive", "naive bayes", "cmi", "algorithm", "math", "em ", "jiang", "how it works", "how hnb",
            "कैसे काम", "ఎలా పని", "எப்படி செயல்", "ಹೇಗೆ ಕೆಲಸ", "कसे कार्य"
        ]):
            return {"reply": self.RESPONSES["hnb_explain"][lang], "lang": lang, "intent": "hnb_explain"}

        # 4. Supported crops / soils / languages list
        if any(kw in low for kw in [
            "supported", "which crop", "list", "soil type", "language",
            "समर्थित", "फसलें", "మద్దతు", "పంటలు", "ஆதரிக்கும்", "பயிர்கள்", "ಬೆಂಬಲಿತ", "ಬೆಳೆಗಳು", "पिके"
        ]):
            crop_list = ", ".join(translate_crop(c, lang) for c in sorted(config.CROP_TO_FERTILIZER_MAPPING.keys()))
            soil_list = ", ".join(translate_soil(s, lang) for s in config.SUPPORTED_SOIL_TYPES)
            text = self.RESPONSES["supported_list"][lang].format(crops=crop_list, soils=soil_list)
            return {"reply": text, "lang": lang, "intent": "supported"}

        # 5. Specific crop inquiry
        matched_crop = _match_crop_in_query(clean_msg)
        if matched_crop:
            crop_label = translate_crop(matched_crop, lang)
            mapped_fert = config.CROP_TO_FERTILIZER_MAPPING.get(matched_crop)
            if mapped_fert:
                text = self.RESPONSES["crop_mapped_msg"][lang].format(
                    crop_label=crop_label,
                    fert_crop=translate_crop(mapped_fert, lang),
                )
            elif matched_crop in config.CROP_TO_FERTILIZER_MAPPING:
                text = self.RESPONSES["crop_unmapped_msg"][lang].format(crop_label=crop_label)
            else:
                text = self.RESPONSES["crop_mapped_msg"][lang].format(
                    crop_label=crop_label,
                    fert_crop=crop_label,
                )
            return {"reply": text, "lang": lang, "intent": "crop_lookup"}

        # 6. Fertilizer & dosage disclaimer inquiry
        if any(kw in low for kw in [
            "fertilizer", "urea", "dap", "dosage", "28-28", "14-35-14", "17-17-17", "20-20", "10-26-26",
            "उर्वरक", "यूरिया", "ఎరువు", "యూరియా", "உரம்", "யூரியா", "ರಸಗೊಬ್ಬರ", "खत", "युरिया"
        ]):
            fert_list = ", ".join(
                translate_fertilizer(f, lang)
                for f in ["Urea", "DAP", "28-28", "14-35-14", "20-20", "17-17-17", "10-26-26"]
            )
            text = self.RESPONSES["fertilizer_info"][lang].format(
                ferts=fert_list,
                disclaimer=translate("disclaimer_text", lang),
            )
            return {"reply": text, "lang": lang, "intent": "fertilizer_info"}

        # 7. NPK / pH / Moisture inquiry
        if any(kw in low for kw in [
            "npk", "nitrogen", "phosphorus", "potassium", "ph", "moisture", "rainfall",
            "नाइट्रोजन", "फास्फोरस", "पोटाश", "నత్రజని", "భాస్వరం", "పొటాషియం",
            "நைட்ரஜன்", "பாஸ்பரஸ்", "பொட்டாசியம்", "ಸಾರಜನಕ", "ರಂಜಕ", "नत्र", "स्फुरद"
        ]):
            return {"reply": self.RESPONSES["npk_ph_guide"][lang], "lang": lang, "intent": "npk_guide"}

        # 8. Greeting / Identity
        if any(kw in low for kw in [
            "hi", "hello", "hey", "agri", "who are you", "namaste", "help",
            "नमस्ते", "नमस्कार", "నమస్కారం", "హలో", "வணக்கம்", "ನಮಸ್ಕಾರ"
        ]):
            return {"reply": self.RESPONSES["greeting"][lang], "lang": lang, "intent": "greeting"}

        # 9. Helpful multilingual fallback
        return {"reply": self.RESPONSES["fallback"][lang], "lang": lang, "intent": "fallback"}


agri_chatbot = AgriChatbot()
