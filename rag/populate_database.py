from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.documents import Document
from langchain_chroma import Chroma
from rag.query_data import get_embedding_function
from dotenv import load_dotenv
import os
import shutil

CHROMA_PATH = "/home/pmm/IMPP/askbookie/chroma"
DATA_PATH = "/home/pmm/IMPP/askbookie/data"

load_dotenv()


def main():
    raw_docs = load_documents()
    processed_docs = create_slide_chunks(raw_docs)
    add_to_chroma(processed_docs)


def load_documents():
    print(f"Loading documents from {DATA_PATH}")
    loader = PyPDFDirectoryLoader(DATA_PATH)
    docs = loader.load()
    print(f"Loaded {len(docs)} slides.")
    return docs


def create_slide_chunks(raw_docs):

    final_docs = []
    total = len(raw_docs)

    for i, doc in enumerate(raw_docs):
        page_num = doc.metadata.get("page")
        source = doc.metadata.get("source")

        prev_text = raw_docs[i - 1].page_content if i > 0 else ""
        next_text = raw_docs[i + 1].page_content if i < total - 1 else ""

        combined = prev_text + "\n\n" + doc.page_content + "\n\n" + next_text

        slide_metadata = {
            "id": f"{source}:slide_{i+1}",
            "page": page_num,
            "slide_number": i + 1,
            "source": source
        }

        final_docs.append(
            Document(page_content=combined, metadata=slide_metadata)
        )

    print(f"Created {len(final_docs)} slide chunks")
    return final_docs


def add_to_chroma(chunks):
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embedding_function()
    )

    new_docs = [c for c in chunks if c.metadata["id"]]

    if new_docs:
        print(f"Adding {len(new_docs)} new chunks...")
        ids = [doc.metadata["id"] for doc in new_docs]
        db.add_documents(new_docs, ids=ids)
        print("Database updated successfully")
    else:
        print("no new documents to add.")

if __name__ == "__main__":
    main()
