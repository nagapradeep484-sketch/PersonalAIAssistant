
import os
import glob
import json
import hashlib

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Configuration
DATA_DIR = "data"
PDF_DB_DIR = "./pdf_db"
MANIFEST_FILE = os.path.join(PDF_DB_DIR, "manifest.json")


# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ChromaDB
vector_store = Chroma(
    collection_name="pdf_documents",
    embedding_function=embeddings,
    persist_directory=PDF_DB_DIR
)


# Text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


# Generate SHA-256 fingerprint of a PDF
def get_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


# Generate a unique ID for each chunk
def generate_chunk_id(source, page, index, content):

    unique_text = (
        source
        + str(page)
        + str(index)
        + content
    )

    return hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()


# Load indexing manifest
def load_manifest():

    if not os.path.exists(MANIFEST_FILE):
        return {"files": {}}

    try:
        with open(MANIFEST_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        print("Warning: Could not read manifest. Rebuilding index information.")
        return {"files": {}}


# Save indexing manifest
def save_manifest(manifest):

    os.makedirs(PDF_DB_DIR, exist_ok=True)

    temp_file = MANIFEST_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    os.replace(temp_file, MANIFEST_FILE)


# Get existing chunk IDs for a PDF
def get_pdf_chunk_ids(source):

    result = vector_store.get(
        where={"source": source}
    )

    return result.get("ids", [])


# Process one PDF
def process_pdf(pdf_file, manifest):

    source = os.path.basename(pdf_file)

    print(f"\nProcessing: {source}")

    # Calculate file fingerprint
    file_hash = get_file_hash(pdf_file)

    old_info = manifest["files"].get(source, {})

    # Skip unchanged PDFs already indexed
    if old_info.get("file_hash") == file_hash:

        print("PDF unchanged. Skipping ingestion.")
        return True

    # Load PDF
    loader = PyPDFLoader(pdf_file)

    documents = loader.load()

    # Split into chunks
    chunks = text_splitter.split_documents(documents)

    old_ids = get_pdf_chunk_ids(source)

    new_ids = []
    new_documents = []

    for index, chunk in enumerate(chunks):

        page = int(chunk.metadata.get("page", 0))

        chunk_id = generate_chunk_id(
            source,
            page,
            index,
            chunk.page_content
        )

        chunk.metadata = {
            "source": source,
            "page": page,
            "chunk_index": index,
            "file_hash": file_hash
        }

        new_ids.append(chunk_id)
        new_documents.append(chunk)

    # Insert or update new chunks
    if new_documents:

        texts = [
            doc.page_content
            for doc in new_documents
        ]

        metadatas = [
            doc.metadata
            for doc in new_documents
        ]

        vectors = embeddings.embed_documents(texts)

        vector_store._collection.upsert(
            ids=new_ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=vectors
        )

    # Remove outdated chunks
    stale_ids = list(set(old_ids) - set(new_ids))

    if stale_ids:

        vector_store.delete(
            ids=stale_ids
        )

        print("Removed outdated chunks:", len(stale_ids))

    # Update manifest
    manifest["files"][source] = {
        "file_hash": file_hash,
        "chunk_ids": new_ids
    }

    print("Chunks processed:", len(new_ids))
    print("PDF updated successfully!")

    return True


# Remove chunks belonging to deleted PDFs
def remove_deleted_pdfs(current_sources, manifest):

    result = vector_store.get()

    all_ids = result.get("ids", [])
    all_metadatas = result.get("metadatas", [])

    deleted_ids = []

    for chunk_id, metadata in zip(all_ids, all_metadatas):

        source = metadata.get("source")

        if source and source not in current_sources:
            deleted_ids.append(chunk_id)

    if deleted_ids:

        vector_store.delete(
            ids=deleted_ids
        )

        print("\nRemoved deleted PDF chunks:", len(deleted_ids))

    # Clean manifest
    for source in list(manifest["files"].keys()):

        if source not in current_sources:
            del manifest["files"][source]

    return manifest


# Load and synchronize all PDFs
def load_pdfs():

    os.makedirs(DATA_DIR, exist_ok=True)

    pdf_files = sorted(
        glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    )

    if not pdf_files:

        print("No PDF files found!")

        return

    manifest = load_manifest()

    current_sources = {
        os.path.basename(pdf)
        for pdf in pdf_files
    }

    successful = 0
    failed = 0

    print("\nStarting PDF synchronization...")

    for pdf_file in pdf_files:

        try:

            if process_pdf(pdf_file, manifest):
                successful += 1

        except Exception as error:

            failed += 1

            print(
                f"Error processing {os.path.basename(pdf_file)}:",
                error
            )

    # Remove chunks from PDFs no longer present
    manifest = remove_deleted_pdfs(
        current_sources,
        manifest
    )

    # Save indexing information
    save_manifest(manifest)

    print("\nPDF synchronization completed!")

    print("Successful PDFs:", successful)
    print("Failed PDFs:", failed)

    print(
        "Total stored chunks:",
        vector_store._collection.count()
    )


# Search PDF documents
def search_pdf(query):

    results = vector_store.similarity_search(
        query,
        k=3
    )

    if not results:

        return "No relevant information found."

    context = ""

    for index, doc in enumerate(results, 1):

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        # PyPDFLoader uses zero-based page indexes
        if isinstance(page, int):
            page = page + 1

        context += (
            f"\nResult {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {doc.page_content}\n"
        )

    return context


# Run independently
if __name__ == "__main__":

    load_pdfs()

    print("\nPDF Search System Ready!")
    print("Type exit to stop.")

    while True:

        question = input(
            "\nAsk about PDFs: "
        )

        if question.lower().strip() == "exit":
            break

        if not question.strip():
            continue

        try:

            print(search_pdf(question))

        except Exception as error:

            print("Search error:", error)

import os
import glob
import json
import hashlib

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Configuration
DATA_DIR = "data"
PDF_DB_DIR = "./pdf_db"
MANIFEST_FILE = os.path.join(PDF_DB_DIR, "manifest.json")


# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ChromaDB
vector_store = Chroma(
    collection_name="pdf_documents",
    embedding_function=embeddings,
    persist_directory=PDF_DB_DIR
)


# Text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


# Generate SHA-256 fingerprint of a PDF
def get_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


# Generate a unique ID for each chunk
def generate_chunk_id(source, page, index, content):

    unique_text = (
        source
        + str(page)
        + str(index)
        + content
    )

    return hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()


# Load indexing manifest
def load_manifest():

    if not os.path.exists(MANIFEST_FILE):
        return {"files": {}}

    try:
        with open(MANIFEST_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        print("Warning: Could not read manifest. Rebuilding index information.")
        return {"files": {}}


# Save indexing manifest
def save_manifest(manifest):

    os.makedirs(PDF_DB_DIR, exist_ok=True)

    temp_file = MANIFEST_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    os.replace(temp_file, MANIFEST_FILE)


# Get existing chunk IDs for a PDF
def get_pdf_chunk_ids(source):

    result = vector_store.get(
        where={"source": source}
    )

    return result.get("ids", [])


# Process one PDF
def process_pdf(pdf_file, manifest):

    source = os.path.basename(pdf_file)

    print(f"\nProcessing: {source}")

    # Calculate file fingerprint
    file_hash = get_file_hash(pdf_file)

    old_info = manifest["files"].get(source, {})

    # Skip unchanged PDFs already indexed
    if old_info.get("file_hash") == file_hash:

        print("PDF unchanged. Skipping ingestion.")
        return True

    # Load PDF
    loader = PyPDFLoader(pdf_file)

    documents = loader.load()

    # Split into chunks
    chunks = text_splitter.split_documents(documents)

    old_ids = get_pdf_chunk_ids(source)

    new_ids = []
    new_documents = []

    for index, chunk in enumerate(chunks):

        page = int(chunk.metadata.get("page", 0))

        chunk_id = generate_chunk_id(
            source,
            page,
            index,
            chunk.page_content
        )

        chunk.metadata = {
            "source": source,
            "page": page,
            "chunk_index": index,
            "file_hash": file_hash
        }

        new_ids.append(chunk_id)
        new_documents.append(chunk)

    # Insert or update new chunks
    if new_documents:

        texts = [
            doc.page_content
            for doc in new_documents
        ]

        metadatas = [
            doc.metadata
            for doc in new_documents
        ]

        vectors = embeddings.embed_documents(texts)

        vector_store._collection.upsert(
            ids=new_ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=vectors
        )

    # Remove outdated chunks
    stale_ids = list(set(old_ids) - set(new_ids))

    if stale_ids:

        vector_store.delete(
            ids=stale_ids
        )

        print("Removed outdated chunks:", len(stale_ids))

    # Update manifest
    manifest["files"][source] = {
        "file_hash": file_hash,
        "chunk_ids": new_ids
    }

    print("Chunks processed:", len(new_ids))
    print("PDF updated successfully!")

    return True


# Remove chunks belonging to deleted PDFs
def remove_deleted_pdfs(current_sources, manifest):

    result = vector_store.get()

    all_ids = result.get("ids", [])
    all_metadatas = result.get("metadatas", [])

    deleted_ids = []

    for chunk_id, metadata in zip(all_ids, all_metadatas):

        source = metadata.get("source")

        if source and source not in current_sources:
            deleted_ids.append(chunk_id)

    if deleted_ids:

        vector_store.delete(
            ids=deleted_ids
        )

        print("\nRemoved deleted PDF chunks:", len(deleted_ids))

    # Clean manifest
    for source in list(manifest["files"].keys()):

        if source not in current_sources:
            del manifest["files"][source]

    return manifest


# Load and synchronize all PDFs
def load_pdfs():

    os.makedirs(DATA_DIR, exist_ok=True)

    pdf_files = sorted(
        glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    )

    if not pdf_files:

        print("No PDF files found!")

        return

    manifest = load_manifest()

    current_sources = {
        os.path.basename(pdf)
        for pdf in pdf_files
    }

    successful = 0
    failed = 0

    print("\nStarting PDF synchronization...")

    for pdf_file in pdf_files:

        try:

            if process_pdf(pdf_file, manifest):
                successful += 1

        except Exception as error:

            failed += 1

            print(
                f"Error processing {os.path.basename(pdf_file)}:",
                error
            )

    # Remove chunks from PDFs no longer present
    manifest = remove_deleted_pdfs(
        current_sources,
        manifest
    )

    # Save indexing information
    save_manifest(manifest)

    print("\nPDF synchronization completed!")

    print("Successful PDFs:", successful)
    print("Failed PDFs:", failed)

    print(
        "Total stored chunks:",
        vector_store._collection.count()
    )


# Search PDF documents
def search_pdf(query):

    results = vector_store.similarity_search(
        query,
        k=3
    )

    if not results:

        return "No relevant information found."

    context = ""

    for index, doc in enumerate(results, 1):

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        # PyPDFLoader uses zero-based page indexes
        if isinstance(page, int):
            page = page + 1

        context += (
            f"\nResult {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {doc.page_content}\n"
        )

    return context


# Run independently
if __name__ == "__main__":

    load_pdfs()

    print("\nPDF Search System Ready!")
    print("Type exit to stop.")

    while True:

        question = input(
            "\nAsk about PDFs: "
        )

        if question.lower().strip() == "exit":
            break

        if not question.strip():
            continue

        try:

            print(search_pdf(question))

        except Exception as error:

            print("Search error:", error)
