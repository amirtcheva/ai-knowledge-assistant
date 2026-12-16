
from vector_store import create_embeddings, search_documents

documents = [
    "Employees receive 20 days of annual paid leave.",
    "Company passwords must never be shared.",
    "Employees must use multi-factor authentication.",
    "Remote employees must attend quarterly team meetings.",
    "Security incidents must be reported to the IT security team immediately."
]

print("Creating document embeddings...")

embeddings = create_embeddings(documents)

question = "How many vacation days do employees get?"

results = search_documents(
    question,
    documents,
    embeddings,
    top_k=3
)

print("\nSearch results:")

for result in results:
    print(f"\nSimilarity: {result['score']:.3f}")
    print(result["text"])
