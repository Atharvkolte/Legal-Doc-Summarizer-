# document_converter.py

import os
import pytesseract
from PIL import Image

# LangChain loaders
from langchain_community.document_loaders import (
    PyPDFLoader, UnstructuredPowerPointLoader, UnstructuredWordDocumentLoader
)

# Extra libs
from striprtf.striprtf import rtf_to_text
from odf.opendocument import load
from odf.text import P


def convert_to_text(file_path):
    """Converts a supported document/image to plain text and saves as .txt"""
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return

    base, ext = os.path.splitext(file_path)
    ext = ext.lower()
    output_file = base + ".txt"
    text = ""

    print(f"⚡ Processing {file_path}...")

    try:
        if ext == ".pdf":
            text = "\n".join([p.page_content for p in PyPDFLoader(file_path).load()])

        elif ext == ".docx":
            text = "\n".join([d.page_content for d in UnstructuredWordDocumentLoader(file_path).load()])

        elif ext == ".pptx":
            text = "\n".join([d.page_content for d in UnstructuredPowerPointLoader(file_path).load()])

        elif ext == ".rtf":
            with open(file_path, "r", encoding="utf-8") as f:
                text = rtf_to_text(f.read())

        elif ext == ".odt":
            def extract_text(element):
                return "".join(
                    node.data if node.nodeType == node.TEXT_NODE else extract_text(node)
                    for node in element.childNodes
                )
            doc = load(file_path)
            text = "\n".join(
                extract_text(p).strip() for p in doc.getElementsByType(P) if extract_text(p).strip()
            )

        elif ext in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]:
            text = pytesseract.image_to_string(Image.open(file_path))

        else:
            print(f"❌ Unsupported file type: {ext}")
            return

    except Exception as e:
        print(f"⚠️ Error while processing {file_path}: {e}")
        return

    store_txt(text, base)
    print(f"✅ Done! Extracted text saved at {output_file}")

def store_txt(text, input_file, output_folder="datatxt"):
    """
    Stores the given text into a .txt file inside the output folder.
    """
    os.makedirs(output_folder, exist_ok=True)

    output_file = os.path.join(
        output_folder, os.path.splitext(os.path.basename(input_file))[0] + ".txt"
    )

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"✅ Stored at: {output_file}")
    return output_file

if __name__ == "__main__":
    file_path = input("Enter file path: ")
    convert_to_text(file_path)
