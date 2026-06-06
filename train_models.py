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

# Train Naive Bayes
model = MultinomialNB()

model.fit(X_train, labels)

print("Model trained successfully!")

print("\nClasses learned:")
print(model.classes_)