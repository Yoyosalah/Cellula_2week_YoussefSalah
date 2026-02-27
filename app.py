import streamlit as st
import pandas as pd
import os
import csv
import time
import matplotlib.pyplot as plt
from transformers import pipeline
from PIL import Image

from imagecaption import get_image_caption


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(BASE_DIR, "database.csv")

def save_to_database(text, classification, probability):
    file_exists = os.path.isfile(DB_FILE)

    with open(DB_FILE, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        # Write header if file is new or empty
        if not file_exists or os.path.getsize(DB_FILE) == 0:
            writer.writerow(["Input Text", "Classification", "Toxic Probability"])

        writer.writerow([text, classification, f"{probability:.4f}"])

def load_database():
    if os.path.isfile(DB_FILE) and os.path.getsize(DB_FILE) > 0:
        try:
            return pd.read_csv(DB_FILE)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=["Input Text", "Classification", "Toxic Probability"])
    else:
        return pd.DataFrame(columns=["Input Text", "Classification", "Toxic Probability"])

@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="unitary/toxic-bert",
        top_k=None,
        framework="pt"
    )

classifier = load_model()

def classify_text(text):
    results = classifier(text)
    highest_harm_probability = 0.0
    for label_data in results[0]:
        if label_data["score"] > highest_harm_probability:
            highest_harm_probability = label_data["score"]
    classification = "Toxic" if highest_harm_probability >= 0.5 else "Non-Toxic"

    return classification, highest_harm_probability

def animated_probability(probability):
    st.subheader("Toxicity Level")

    progress_bar = st.progress(0)
    number_placeholder = st.empty()

    percentage = int(probability * 100)

    for i in range(percentage + 1):
        time.sleep(0.01)
        progress_bar.progress(i)
        number_placeholder.markdown(f"### {i}%")

    if probability >= 0.5:
        st.error(f"Final Toxicity: {percentage}%")
    else:
        st.success(f"Final Toxicity: {percentage}%")

def show_global_statistics(df):
    toxic_count = (df["Classification"] == "Toxic").sum()
    non_toxic_count = (df["Classification"] == "Non-Toxic").sum()
    total = toxic_count + non_toxic_count

    if total == 0:
        st.info("No statistics available yet.")
        return

    toxic_percentage = toxic_count / total

    # --- Create figure ---
    fig, ax = plt.subplots()

    # Match Streamlit dark background
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # Modern dark-mode colors
    colors = ["#ff4b4b", "#00c2ff"]  # Toxic = red, Non-toxic = cyan

    wedges, texts = ax.pie(
        [toxic_count, non_toxic_count],
        labels=["Toxic", "Non-Toxic"],
        colors=colors,
        startangle=90,
        wedgeprops=dict(width=0.4),
        textprops=dict(color="white", fontsize=11)
    )

    # Center text
    ax.text(
        0, 0,
        f"{int(toxic_percentage * 100)}%\nToxic",
        ha='center',
        va='center',
        fontsize=18,
        fontweight='bold',
        color="white"
    )

    ax.axis("equal")
    st.subheader("Overall Toxicity Distribution")
    st.pyplot(fig)

st.set_page_config(page_title="Toxic Content Classifier", layout="centered")

st.markdown("""
<style>
    .stButton>button {
        border-radius: 8px;
        height: 3em;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.title("Toxic Content Classifier")

tab_main, tab_db = st.tabs(["Classifier", "Database Viewer"])


with tab_main:

    st.header("Input")
    user_text = st.text_area("Enter text OR upload an image:")
    uploaded_file = st.file_uploader("Upload or paste image (optional)",type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        with st.spinner("Generating caption..."):
            caption = get_image_caption(image)

        st.info(f"Generated Caption: {caption}")
        user_text = caption
    st.divider()

    if st.button("Predict"):
        if user_text.strip():
            with st.spinner("Analyzing..."):
                classification, probability = classify_text(user_text)
                save_to_database(user_text, classification, probability)

            if classification == "Toxic":
                st.error(f"Classification: {classification}")
            else:
                st.success(f"Classification: {classification}")
            animated_probability(probability)
        else:
            st.warning("Please enter text or upload an image.")

with tab_db:

    st.header("Stored Classifications")
    df = load_database()
    if not df.empty:
        st.dataframe(df, use_container_width=True)
        show_global_statistics(df)
        st.download_button("Download Database CSV",df.to_csv(index=False),file_name="database.csv",mime="text/csv")
    else:
        st.info("Database is empty.")