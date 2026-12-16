
import ollama

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "user",
            "content": "Explain what Retrieval-Augmented Generation (RAG) is in two sentences."
        }
    ]
)

print(response.message.content)

embedding = ollama.embed(
    model="nomic-embed-text",
    input="Employees receive 20 days of annual paid leave."
)

print("\nEmbedding generated successfully!")
print("Vector dimensions:", len(embedding.embeddings[0]))
