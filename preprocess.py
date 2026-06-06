import re

STOPWORDS = {
    "the", "is", "and", "a", "an",
    "of", "to", "in", "for", "on", "with"
}


def preprocess(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation, numbers, special chars
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Tokenization
    tokens = text.split()

    # Stopword Removal
    tokens = [word for word in tokens if word not in STOPWORDS]

    return tokens


sample_text = """
ABC Electronics
INVOICE
Invoice Number: INV-1001
Customer: John Doe
Laptop Repair: $120
Service Charge: $30
Total Amount: $150
Thank you for your payment.
"""

processed_tokens = preprocess(sample_text)

print("Processed Tokens:\n")
print(processed_tokens)