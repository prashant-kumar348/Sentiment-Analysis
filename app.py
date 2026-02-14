import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------
# Page Config
# --------------------------------
st.set_page_config(page_title="Sentiment Analysis", layout="centered")

# --------------------------------
# Theme Toggle
# --------------------------------
dark_mode = st.sidebar.toggle("🌗 Dark Mode")

if dark_mode:
    st.markdown("""
        <style>
        /* MAIN APP ONLY */
        .stApp {
            background-color: #0E1117;
            color: #E5E7EB;
        }

        .stApp h1, .stApp h2, .stApp h3 {
            color: #6EC1FF;
        }

        .stApp p, .stApp label, .stApp div {
            color: #E5E7EB;
        }

        .stTextInput input {
            background-color: #1F2933;
            color: #FFFFFF;
        }

        .stTextInput input::placeholder {
            color: #9CA3AF;
        }

        .stSuccess {
            color: #22C55E;
        }

        .stInfo {
            color: #38BDF8;
        }

        .stError {
            color: #F87171;
        }

        /* SIDEBAR – KEEP DEFAULT */
        [data-testid="stSidebar"] * {
            color: inherit !important;
        }
        </style>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
        <style>
        /* MAIN APP ONLY */
        .stApp {
            background-color: #FFFFFF;
            color: #1F2937;
        }

        .stApp h1, .stApp h2, .stApp h3 {
            color: #1E3A8A;
        }

        .stApp p, .stApp label, .stApp div {
            color: #1F2937;
        }

        .stTextInput input {
            background-color: #F9FAFB;
            color: #000000;
        }

        .stTextInput input::placeholder {
            color: #6B7280;
        }

        .stSuccess {
            color: #15803D;
        }

        .stInfo {
            color: #2563EB;
        }

        .stError {
            color: #DC2626;
        }

        /* SIDEBAR – KEEP DEFAULT */
        [data-testid="stSidebar"] * {
            color: inherit !important;
        }
        </style>
    """, unsafe_allow_html=True)

# --------------------------------
# Title
# --------------------------------
st.title("🧠 Sentiment Analysis Web App")
st.write("Sidebar text remains unchanged in both themes")

# --------------------------------
# Sidebar Controls (UNCHANGED LOOK)
# --------------------------------
st.sidebar.header("Controls")

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload Training CSV",
    type=["csv"]
)

option = st.sidebar.radio(
    "Choose Mode",
    ("📊 Analyze CSV", "✍️ Enter Text")
)

# --------------------------------
# Train Model
# --------------------------------
@st.cache_resource
def train_model(data):
    X = data["review"]
    y = data["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y if y.nunique() > 1 else None
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("nb", MultinomialNB(alpha=0.3))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return model, accuracy, X_test, y_test, y_pred

# --------------------------------
# Main Logic
# --------------------------------
if uploaded_file is None:
    st.info("⬅️ Upload a CSV file from the sidebar to start")

else:
    data = pd.read_csv(uploaded_file)

    if "review" not in data.columns or "sentiment" not in data.columns:
        st.error("CSV must contain 'review' and 'sentiment' columns")
    else:
        model, accuracy, X_test, y_test, y_pred = train_model(data)

        if option == "📊 Analyze CSV":
            st.subheader("📊 Dataset Preview")
            st.dataframe(data)

            st.subheader("✅ Model Accuracy")
            st.write(f"Accuracy: **{accuracy * 100:.2f}%**")

            st.subheader("📈 Classification Report")
            st.text(classification_report(y_test, y_pred))

        if option == "✍️ Enter Text":
            st.subheader("✍️ Enter a Review")

            user_review = st.text_input("Type your review:")

            if user_review:
                prediction = model.predict([user_review])[0]
                st.success(f"Predicted Sentiment: **{prediction}**")
