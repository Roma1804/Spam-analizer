import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import pickle
import os
import re
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def preprocess_text(text):
    try:
        if not isinstance(text, str):
            text = str(text)
        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
        text = re.sub(r"\S+@\S+", "", text)
        # Зберігаємо знаки оклику та цифри
        text = re.sub(r"[^a-zA-Z0-9\s!0-9]", "", text)
        logger.debug(f"Оброблений текст: {text[:100]}...")
        return text
    except Exception as e:
        logger.error(f"Помилка під час обробки тексту: {e}")
        return ""

def load_spam_emails(path, label):
    logger.info(f"Завантаження даних із {path} з міткою {label}...")
    emails = []
    for filename in os.listdir(path):
        try:
            with open(os.path.join(path, filename), encoding="latin1") as f:
                content = f.read()
                if content.strip():
                    emails.append((preprocess_text(content), label))
                else:
                    logger.warning(f"Порожній файл: {filename}")
        except Exception as e:
            logger.error(f"Помилка при читанні файлу {filename}: {e}")
    logger.info(f"Завантажено {len(emails)} листів із {path}")
    return emails

def prepare_spam_dataset():
    logger.info("Підготовка датасету для спаму...")
    spam = load_spam_emails("data/Spam/spam", 1)
    ham = load_spam_emails("data/Spam/easy_ham", 0)
    df_spam = pd.DataFrame(spam + ham, columns=["text", "label"])
    logger.info(f"Розподіл класів у df_spam: {df_spam['label'].value_counts().to_dict()}")
    logger.info(f"Приклади df_spam: {df_spam[['text', 'label']].sample(5, random_state=42).to_dict()}")
    return df_spam

def prepare_fraud_dataset(max_samples=10000):
    logger.info("Підготовка датасету для шахрайства...")
    try:
        df1 = pd.read_csv("data/Fraud/SpamAssasin.csv")
        df2 = pd.read_csv("data/Fraud/TREC_07.csv")
        df1['label'] = df1['label'].map({'spam': 1, 'ham': 0, 1: 1, 0: 0, 'nan': 0}).fillna(0).astype(int)
        df2['label'] = df2['label'].map({'spam': 1, 'ham': 0, 1: 1, 0: 0, 'nan': 0}).fillna(0).astype(int)
        df1 = df1.sample(min(len(df1), max_samples // 2), random_state=42)
        df2 = df2.sample(min(len(df2), max_samples // 2), random_state=42)
        df_fraud = pd.concat([df1[['body', 'label']].rename(columns={'body': 'text'}),
                             df2[['body', 'label']].rename(columns={'body': 'text'})])
        df_fraud['text'] = df_fraud['text'].apply(preprocess_text)
        df_fraud = df_fraud[df_fraud['text'].str.strip() != '']
        logger.info(f"Розподіл класів у df_fraud: {df_fraud['label'].value_counts().to_dict()}")
        logger.info(f"Розмір df_fraud: {len(df_fraud)}")
        logger.info(f"Приклади df_fraud: {df_fraud[['text', 'label']].sample(5, random_state=42).to_dict()}")
        return df_fraud
    except Exception as e:
        logger.error(f"Помилка при завантаженні датасетів для шахрайства: {e}")
        raise

def get_top_features(vectorizer, model, n=10):
    try:
        feature_names = vectorizer.get_feature_names_out()
        if isinstance(model, RandomForestClassifier) or isinstance(model, GradientBoostingClassifier):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:n]
            return [(feature_names[i], importances[i]) for i in indices]
        elif isinstance(model, LogisticRegression):
            coef = model.coef_[0]
            indices = np.argsort(np.abs(coef))[::-1][:n]
            return [(feature_names[i], coef[i]) for i in indices]
        else:
            return []
    except Exception as e:
        logger.error(f"Помилка при отриманні топ-ознак: {e}")
        return []

def train_spam_classifier(df, model_dir="spam_model"):
    logger.info("Тренування класифікатора спаму...")
    vectorizer = TfidfVectorizer(max_features=12000, ngram_range=(1, 4))
    X = vectorizer.fit_transform(df["text"])
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    logger.info(f"Розподіл класів після SMOTE: {np.bincount(y_train)}")

    model = RandomForestClassifier(n_estimators=400, max_depth=30, min_samples_split=10, min_samples_leaf=3, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    logger.info("Показники класифікатора спаму:")
    logger.info("\n" + classification_report(y_test, y_pred, zero_division=0))
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='f1_weighted')
    logger.info(f"Показники крос-валідації (cv=3): {cv_scores.mean():.2f} ± {cv_scores.std():.2f}")
    logger.info(f"Топ-10 ознак спаму: {get_top_features(vectorizer, model)}")

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    try:
        with open(os.path.join(model_dir, "random_forest_model.pkl"), "wb") as f:
            pickle.dump(model, f)
        with open(os.path.join(model_dir, "tfidf_vectorizer.pkl"), "wb") as f:
            pickle.dump(vectorizer, f)
        logger.info(f"Модель для спаму збережено у {model_dir}")
    except Exception as e:
        logger.error(f"Помилка при збереженні моделі спаму: {e}")
        raise
    return model, vectorizer

def train_fraud_classifier(df, model_dir="fraud_model"):
    logger.info("Тренування класифікатора шахрайства...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 3))
    X = vectorizer.fit_transform(df["text"])
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    logger.info(f"Розподіл класів після SMOTE: {np.bincount(y_train)}")

    model = GradientBoostingClassifier(n_estimators=150, max_depth=8, learning_rate=0.2, subsample=0.8, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    logger.info("Показники класифікатора шахрайства:")
    logger.info("\n" + classification_report(y_test, y_pred, zero_division=0))
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='f1_weighted')
    logger.info(f"Показники крос-валідації (cv=3): {cv_scores.mean():.2f} ± {cv_scores.std():.2f}")
    logger.info(f"Топ-10 ознак шахрайства: {get_top_features(vectorizer, model)}")

    # Спробуємо LogisticRegression як альтернативу
    logger.info("Тренування альтернативного класифікатора шахрайства (LogisticRegression)...")
    lr_model = LogisticRegression(max_iter=2000, random_state=42)
    lr_model.fit(X_train, y_train)
    lr_y_pred = lr_model.predict(X_test)
    logger.info("Показники LogisticRegression для шахрайства:")
    logger.info("\n" + classification_report(y_test, lr_y_pred, zero_division=0))
    lr_cv_scores = cross_val_score(lr_model, X, y, cv=5, scoring='f1_weighted')
    logger.info(f"Показники крос-валідації LogisticRegression (cv=3): {lr_cv_scores.mean():.2f} ± {lr_cv_scores.std():.2f}")
    logger.info(f"Топ-10 ознак шахрайства (LogisticRegression): {get_top_features(vectorizer, lr_model)}")

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    try:
        with open(os.path.join(model_dir, "gradient_boosting_model.pkl"), "wb") as f:
            pickle.dump(lr_model, f)
        with open(os.path.join(model_dir, "tfidf_vectorizer.pkl"), "wb") as f:
            pickle.dump(vectorizer, f)
        logger.info(f"Модель для шахрайства збережено у {model_dir}")
    except Exception as e:
        logger.error(f"Помилка при збереженні моделі шахрайства: {e}")
        raise
    return lr_model, vectorizer

def main():
    df_spam = prepare_spam_dataset()
    df_fraud = prepare_fraud_dataset(max_samples=10000)
    train_spam_classifier(df_spam)
    train_fraud_classifier(df_fraud)

if __name__ == "__main__":
    main()