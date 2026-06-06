from sklearn.feature_extraction.text import TfidfVectorizer

documents = [
    "invoice payment total amount",
    "education skills experience projects",
    "patient diagnosis treatment doctor"
]

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(documents)

print("Vocabulary:\n")
print(vectorizer.get_feature_names_out())

print("\nTF-IDF Matrix Shape:")
print(X.shape)

print("\nTF-IDF Matrix:\n")
print(X.toarray())