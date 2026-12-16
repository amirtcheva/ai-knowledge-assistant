
from document_processor import chunk_text

sample_text = """
Employees receive 20 days of annual paid leave.
Vacation must be requested 14 days in advance.
Remote employees attend quarterly meetings.
Employees must complete annual security training.
"""

chunks = chunk_text(sample_text, chunk_size=100, overlap=20)

print(f"Number of chunks: {len(chunks)}")

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}:")
    print(chunk)
