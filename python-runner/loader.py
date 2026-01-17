from PyPDF2 import PdfReader
import os

def load_pdf_text(path):
    filePath = os.path.join("../", os.getcwd(), "docs", path)
    reader = PdfReader(filePath)
    text = ""
    for page in reader.pages:
        txt = page.extract_text()
        if txt:
            text += txt + "\n"
    return text

def load_text(path):
    filePath = os.path.join(os.getcwd(), "docs", path)
    with open(filePath, "r", encoding="utf-8") as f:
        return f.read()

def filetyper(path:str):
    # run different functions based on type
    if path.endswith(".txt"):
        load_text(path)
    if path.endswith(".pdf"):
        load_pdf_text(path)

all_text = ""

for file in os.listdir("docs"):
    if file.endswith(".txt") or file.endswith(".pdf"):
        if file.endswith(".txt"):
            all_text += load_text(file) + "\n"
        elif file.endswith(".pdf"):
            all_text += load_pdf_text(file) + "\n"
print(f"Text is: {len(all_text)} chars long.")