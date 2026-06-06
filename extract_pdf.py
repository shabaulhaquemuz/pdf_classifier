import os
from PyPDF2 import PdfReader

TRAIN_FOLDER = "training_pdfs"

for category in os.listdir(TRAIN_FOLDER):

    category_path = os.path.join(TRAIN_FOLDER, category)

    if not os.path.isdir(category_path):
        continue

    print(f"\n===== CATEGORY: {category} =====")

    for file in os.listdir(category_path):

        if file.endswith(".pdf"):

            pdf_path = os.path.join(category_path, file)

            try:
                reader = PdfReader(pdf_path)

                text = ""

                for page in reader.pages:
                    page_text = page.extract_text()

                    if page_text:
                        text += page_text

                print(f"\nFile: {file}")
                print("-" * 40)
                print(text[:300])  # first 300 chars only

            except Exception as e:
                print(f"Error reading {file}: {e}")