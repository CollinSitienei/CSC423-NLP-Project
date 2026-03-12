import streamlit as st
import pandas as pd
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# --- PROJECT SETTINGS ---
st.set_page_config(page_title="Kenyan Language ID", layout="wide")

# --- 1. DATA LOADING & PREPROCESSING ---
def clean_text(text):
    text = text.lower() # Lowercasing
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text) # Remove punctuation
    text = text.strip() # Remove extra spaces
    return text

@st.cache_data
def load_and_train():
    # Load dataset
    df = pd.read_csv("dataset.csv")
    df['Clean_Text'] = df['Text'].apply(clean_text)
    
    # Feature Extraction: Character n-grams (2-3) as recommended in instructions
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 3))
    X = vectorizer.fit_transform(df['Clean_Text'])
    y = df['Language']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model 1: Naive Bayes
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    
    # Model 2: Logistic Regression (For Comparison)
    lr_model = LogisticRegression()
    lr_model.fit(X_train, y_train)
    
    return vectorizer, nb_model, lr_model, X_test, y_test

vectorizer, nb_model, lr_model, X_test, y_test = load_and_train()

# --- 2. USER INTERFACE (STREAMLIT) ---
st.title("🇰🇪 Kenyan Language Identification System")
st.markdown("### CSC423 NLP Term Project")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Test the Model")
    user_input = st.text_input("Enter a short sentence (English, Swahili, Sheng, or Luo):", "Sasa wasee rada?")
    
    if st.button("Predict Language"):
        cleaned = clean_text(user_input)
        vec_input = vectorizer.transform([cleaned])
        
        # Prediction
        prediction = nb_model.predict(vec_input)[0]
        st.success(f"The predicted language is: **{prediction}**")

with col2:
    st.subheader("Model Evaluation & Comparison")
    nb_preds = nb_model.predict(X_test)
    lr_preds = lr_model.predict(X_test)
    
    st.write(f"**Naive Bayes Accuracy:** {accuracy_score(y_test, nb_preds):.2%}")
    st.write(f"**Logistic Regression Accuracy:** {accuracy_score(y_test, lr_preds):.2%}")
    
    if st.checkbox("Show Detailed Metrics (F1-Score/Recall)"):
        st.text("Naive Bayes Report:")
        st.code(classification_report(y_test, nb_preds))

st.info("Bonus Feature: This system uses Character N-Grams to handle code-mixed Sheng and Swahili effectively.")