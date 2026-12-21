
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(
    collection_name="personal_assistant_memory",
    embedding_function=embeddings,
    persist_directory="./vector_db"
)


def save_memory(text):

    existing = vector_store.similarity_search(
        text,
        k=1
    )

    if existing and existing[0].page_content == text:
        print("Memory already exists!")
        return

    vector_store.add_texts(texts=[text])

    print("Memory saved successfully!")


def search_memory(query):

    results = vector_store.similarity_search(
        query,
        k=3
    )
    

    return [doc.page_content for doc in results]
def remember(text):
    save_memory(text)
