import pickle
import os
import re
import logging
from flask import Flask, request, render_template, jsonify

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

def preprocess_text(text):
    try:
        if not isinstance(text, str):
            text = str(text)
        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
        text = re.sub(r"\S+@\S+", "", text)
        # Зберігаємо знаки оклику та цифри
        text = re.sub(r"[^a-zA-Z0-9\s!0-9]", "", text)
        logger.info(f"Оброблений текст у app.py: {text[:100]}...")
        return text
    except Exception as e:
        logger.error(f"Помилка під час обробки тексту: {e}")
        return ""

def load_models(spam_model_dir="spam_model", fraud_model_dir="fraud_model"):
    logger.info("Завантаження моделей...")
    try:
        with open(os.path.join(spam_model_dir, "random_forest_model.pkl"), "rb") as f:
            spam_model = pickle.load(f)
        with open(os.path.join(spam_model_dir, "tfidf_vectorizer.pkl"), "rb") as f:
            spam_vectorizer = pickle.load(f)
        with open(os.path.join(fraud_model_dir, "gradient_boosting_model.pkl"), "rb") as f:
            fraud_model = pickle.load(f)
        with open(os.path.join(fraud_model_dir, "tfidf_vectorizer.pkl"), "rb") as f:
            fraud_vectorizer = pickle.load(f)
        logger.info("Моделі завантажено успішно!")
        return spam_model, spam_vectorizer, fraud_model, fraud_vectorizer
    except Exception as e:
        logger.error(f"Помилка в завантаженні моделей: {e}")
        raise

def predict_email(text, spam_model, spam_vectorizer, fraud_model, fraud_vectorizer):
    try:
        text = preprocess_text(text)
        if not text.strip():
            logger.warning("Порожній текст після обробки")
            return {"is_spam": False, "is_fraud": False, "spam_prob": 0.0, "fraud_prob": 0.0}
        vectorized = spam_vectorizer.transform([text])
        spam_pred = spam_model.predict(vectorized)[0]
        spam_prob = spam_model.predict_proba(vectorized)[0][1]
        vectorized = fraud_vectorizer.transform([text])
        fraud_pred = fraud_model.predict(vectorized)[0]
        fraud_prob = fraud_model.predict_proba(vectorized)[0][1]
        logger.info(f"Spam prediction: {spam_pred} (prob: {spam_prob:.2f}), Fraud prediction: {fraud_pred} (prob: {fraud_prob:.2f})")
        return {
            "is_spam": bool(spam_pred),
            "is_fraud": bool(fraud_pred),
            "spam_prob": float(spam_prob),
            "fraud_prob": float(fraud_prob)
        }
    except Exception as e:
        logger.error(f"Помилка в прогнозуванні: {e}")
        return {"is_spam": False, "is_fraud": False, "spam_prob": 0.0, "fraud_prob": 0.0}

spam_model, spam_vectorizer, fraud_model, fraud_vectorizer = load_models()

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    email_text = data.get("email_text")
    if not email_text:
        return jsonify({"error": "Будь ласка, введіть текст електронного листа!"}), 400
    logger.info(f"Отримано текст для передбачення: {email_text[:100]}...")
    result = predict_email(email_text, spam_model, spam_vectorizer, fraud_model, fraud_vectorizer)
    return jsonify({
        "email_text": email_text,
        "is_spam": result["is_spam"],
        "is_fraud": result["is_fraud"],
        "spam_prob": result["spam_prob"],
        "fraud_prob": result["fraud_prob"]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)