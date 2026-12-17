
from storage import save_documents, load_documents
from vector_store import create_embeddings

documents = [
    "Employees receive 20 days of annual paid leave.",
    "Company passwords must never be shared."
]

sources = [
    "employee_handbook.txt",
    "security_policy.txt"
]

embeddings = create_embeddings(documents)

save_documents(documents, sources, embeddings)

loaded_documents, loaded_sources, loaded_embeddings = load_documents()

print("Documents loaded:", len(loaded_documents))
print("Sources:", loaded_sources)
print("Embedding dimensions:", loaded_embeddings.shape)
