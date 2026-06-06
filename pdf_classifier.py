import os
import csv
import re

from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


# -------------------------
# PDF Extraction
# -------------------------
def extract_text(pdf_path):
    try:
        reader = PdfReader(pdf_path)

        if reader.is_encrypted:
            return None, "Encrypted PDF"

        text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + " "

        if not text.strip():
            return None, "No text found"

        return text, "Success"

    except Exception as e:
        return None, str(e)


# -------------------------
# NLP Preprocessing
# -------------------------
STOPWORDS = {
    "the", "is", "and", "a", "an",
    "of", "to", "in", "for", "on", "with"
}


def preprocess(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    tokens = text.split()

    tokens = [
        word
        for word in tokens
        if word not in STOPWORDS
    ]

    return " ".join(tokens)


# -------------------------
# Load Training Data
# -------------------------
train_texts = []
train_labels = []

TRAIN_FOLDER = "training_pdfs"

for category in os.listdir(TRAIN_FOLDER):

    category_path = os.path.join(TRAIN_FOLDER, category)

    if not os.path.isdir(category_path):
        continue

    for file in os.listdir(category_path):

        if file.endswith(".pdf"):

            pdf_path = os.path.join(category_path, file)

            text, status = extract_text(pdf_path)

            if text:

                processed_text = preprocess(text)

                train_texts.append(processed_text)

                train_labels.append(category)

print(f"Training Samples: {len(train_texts)}")


# -------------------------
# TF-IDF
# -------------------------
vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(train_texts)

print("TF-IDF Vectorization Complete")


# -------------------------
# Naive Bayes Training
# -------------------------
model = MultinomialNB()

model.fit(X_train, train_labels)

print("Naive Bayes Model Trained")


# -------------------------
# Predict Test PDFs
# -------------------------
results = []

TEST_FOLDER = "test_pdfs"

for file in os.listdir(TEST_FOLDER):

    if not file.endswith(".pdf"):
        continue

    pdf_path = os.path.join(TEST_FOLDER, file)

    text, status = extract_text(pdf_path)

    if text is None:

        results.append([
            file,
            "N/A",
            0.0,
            status
        ])

        continue

    processed_text = preprocess(text)

    X_test = vectorizer.transform(
        [processed_text]
    )

    prediction = model.predict(X_test)[0]

    confidence = round(
        max(model.predict_proba(X_test)[0]),
        2
    )

    results.append([
        file,
        prediction,
        confidence,
        "Success"
    ])


# -------------------------
# Save CSV
# -------------------------
os.makedirs("output", exist_ok=True)

output_file = "output/results.csv"

with open(
    output_file,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "filename",
        "predicted_category",
        "confidence_score",
        "status"
    ])

    writer.writerows(results)

print(f"\nResults saved to {output_file}")