import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer#слова переводимо в вектори
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import pickle
import os
import re
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def preprocess_text(text):
    try:
        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)#або або, flags дозволя працювати з багатострочним текстом
        text = re.sub(r"\S+@\S+", "", text)
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        return text
    except Exception as e:
        logger.error(f"Помилка під час обробки тексту: {e}")
        return ""

def load_data():
    logger.info("Завантаження даних...")
    data = {
        "text" : [
            'Win a million dollars now click here',
            'Dear user your account is compromised',
            'Meeting tomorrow at 10am',
            'Free gift card click to claim',
            'Project update please review',
            'Get rich quick invest now',
            'Team meeting rescheduled to Friday',
            'Claim your prize urgent',
            'Join our team for a new project',
            'Exclusive offer just for you',
            'Weekly report is ready',
            'You won a free trip click now'
        ],
        "is_spam" : [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        "is_fraud" : [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    }
    df = pd.DataFrame(data)
    df["text"] = df["text"].apply(preprocess_text)#застосовується ко кожної строчки наша функція перетворює текст в числа
    logger.info("Дані завантажено і оброблено успішно!")
    return df

def train_spam_classifier(df, model_dir="spam_model"):# model_dir длятого куди зберегти модель
    logger.info("Тренування класифікатора спаму...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))#ліміт скільки слів буде використовуватись для аналізу ngram_range враховує або одне слово або пару
    X = vectorizer.fit_transform(df["text"])#слова в числові дані
    y = df["is_spam"].values

    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
    model.fit(X_train, Y_train)

    y_pred = model.predict(X_test)
    logger.info("Показники класифікатора спаму: ")
    logger.info("\n" + classification_report(Y_test, y_pred))
    cv_scores = cross_val_score(model, X, y, cv=3)
    logger.info("\n" + "Показники крос-валідації (cv=3)" + "\n" + str(cv_scores.mean()) + str(cv_scores.std()))

    if not os.path.exists(model_dir):#якщо model_dir не існує в main.py ми її створюємо
        os.makedirs(model_dir)
    with open(os.path.join(model_dir, "random_forest_model.pkl"), "wb") as f:#допомагає обєднати шляхи, якщо файлу нема  wb програма створить його сама
        pickle.dump(model, f)
    with open(os.path.join(model_dir, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    logger.info(f"Модель для спаму збережено у {model_dir}")
    return model, vectorizer

def train_fraud_classifier(df, model_dir="fraud_model"):# model_dir длятого куди зберегти модель
    logger.info("Тренування класифікатора шахрайства...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))#ліміт скільки слів буде використовуватись для аналізу ngram_range враховує або одне слово або пару
    X = vectorizer.fit_transform(df["text"])#слова в числові дані
    y = df["is_fraud"].values

    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_train, Y_train)

    y_pred = model.predict(X_test)
    logger.info("Показники класифікатора шахрайства: ")
    logger.info("\n" + classification_report(Y_test, y_pred))
    cv_scores = cross_val_score(model, X, y, cv=3)
    logger.info("\n" + "Показники крос-валідації (cv=3)" + "\n" + str(cv_scores.mean()) + str(cv_scores.std()))

    if not os.path.exists(model_dir):#якщо model_dir не існує в main.py ми її створюємо
        os.makedirs(model_dir)
    with open(os.path.join(model_dir, "gradient_boosting_model.pkl"), "wb") as f:#допомагає обєднати шляхи, якщо файлу нема  wb програма створить його сама
        pickle.dump(model, f)
    with open(os.path.join(model_dir, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    logger.info(f"Модель для шахрайства збережено у {model_dir}")
    return model, vectorizer

def load_models(spam_model_dir="spam_model", fraud_model_dir="fraud_model"):
    logger.info("Завантаження моделей...")
    with open(os.path.join(spam_model_dir, "random_forest_model.pkl"), "rb") as f:
        spam_model = pickle.load(f)
    with open(os.path.join(fraud_model_dir, "gradient_boosting_model.pkl"), "rb") as f:
        fraud_model = pickle.load(f)
    with open(os.path.join(spam_model_dir, "tfidf_vectorizer.pkl"), "rb") as f:
        spam_vectorizer = pickle.load(f)
    with open(os.path.join(fraud_model_dir, "tfidf_vectorizer.pkl"), "rb") as f:
        fraud_vectorizer = pickle.load(f)
    logger.info("Моделі завантажено успішно!")
    return spam_model, spam_vectorizer, fraud_model, fraud_vectorizer

def predict_email(text, spam_model, spam_vectorizer, fraud_model, fraud_vectorizer):
    try:
        text = preprocess_text(text)
        vectorized = spam_vectorizer.transform([text])
        spam_pred = spam_model.predict(vectorized)[0]

        vectorized = fraud_vectorizer.transform([text])
        fraud_pred = fraud_model.predict(vectorized)[0]

        return {
            "is_spam" : bool(spam_pred),
            "is_fraud" : bool(fraud_pred)
        }
    except Exception as e:
        logger.error(f"Помилка в прогнозуванні: {e}")
        return ""

def main():
    df = load_data()
    spam_model, spam_vectorizer = train_spam_classifier(df)
    fraud_model, fraud_vectorizer = train_fraud_classifier(df)

    spam_model, spam_vectorizer, fraud_model, fraud_vectorizer = load_models()

    test_email = "Click me here to claim your free prize!"

    result = predict_email(test_email, spam_model, spam_vectorizer, fraud_model, fraud_vectorizer)
    logger.info(f"Тестове повідомлення: {test_email}")
    logger.info(f"Спам: {result['is_spam']}, Шахрайство: {result['is_fraud']}")

if __name__ == "__main__":
    main()

#провести пошук по сітці
#та підібрати гіперпараметр