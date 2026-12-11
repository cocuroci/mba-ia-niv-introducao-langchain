import os
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_postgres.vectorstores import PGVector
from dotenv import load_dotenv

load_dotenv()

for k in ["PGVECTOR_URL", "PGVECTOR_COLLECTION", "GOOGLE_EMBEDDING_MODEL"]:
    if not os.getenv(k):
        raise RuntimeError(f"Environment variable {k} is not set")

query = "Tellme more about gpt-5 thinking evaluation and performance results comparing to gtp-4"
embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("GOOGLE_EMBEDDING_MODEL"))
store = PGVector(
    embeddings=embeddings,
    collection_name=os.getenv("PGVECTOR_COLLECTION"),
    connection=os.getenv("PGVECTOR_URL"),
    use_jsonb=True
)

results = store.similarity_search_with_score(query, k=10)

for i, (doc, score) in enumerate(results, start=1):
    print("=" * 50)
    print(f"Resultado {i} score {score:.2f}")
    print("=" * 50)
    print("Texto:")
    print(f"{doc.page_content}")
    print()
    print("Metadados:")
    for k, v in doc.metadata.items():
        print(f"{k} {v}")