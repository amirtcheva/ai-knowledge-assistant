
from vector_store import create_embeddings, search_documents
from rag import generate_answer

documents = [
    "Employees receive 20 days of annual paid leave.",
    "Company passwords must never be shared.",
    "Employees must use multi-factor authentication.",
    "Remote employees must attend quarterly team meetings.",
    "Security incidents must be reported to the IT security team immediately."
]

embeddings = create_embeddings(documents)

question = "How many vacation days do employees get?"

results = search_documents(
    question,
    documents,
    embeddings,
    top_k=3
)

answer = generate_answer(question, results)

print("\nAI ANSWER:")
print(answer)
