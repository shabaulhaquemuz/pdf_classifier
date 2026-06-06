from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Training Data
documents = [
    "invoice payment total amount",
    "invoice tax payment amount",
    "education skills experience projects",
    "python java skills education",
    "patient diagnosis treatment doctor",
    "medical report diagnosis treatment"
]

labels = [
    "Invoice",
    "Invoice",
    "Resume",
    "Resume",
    "Medical",
    "Medical"
]

# TF-IDF
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(documents)

# Train model
model = MultinomialNB()
model.fit(X_train, labels)

# New document
new_document = [
    "invoice amount payment total"
]

X_test = vectorizer.transform(new_document)

prediction = model.predict(X_test)[0]

confidence = max(model.predict_proba(X_test)[0])

print("Prediction:", prediction)
print("Confidence:", round(confidence, 2))