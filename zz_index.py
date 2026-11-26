from pinecone import Pinecone, ServerlessSpec
import os

pc = Pinecone(api_key="pcsk_vRV2m_QJGuzpk5kidpocGjiuwaVpYjRGvNKAQ7ZNqGmteS9epkiR4AtDaFvevYNLuGbDk")

index_name = "medical-index"

# 1. Delete the old 1024-dimension index if it exists
if index_name in [index.name for index in pc.list_indexes()]:
    pc.delete_index(index_name)

# 2. Create a new index explicitly configured for 384 dimensions
pc.create_index(
    name=index_name,
    dimension=384, # <-- Explicitly set to match all-MiniLM-L6-v2
    metric="cosine",
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1"
    )
)