import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./my_local_vectordb")

embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

dataset_tech = [
    {"id": "t1", "text": "Apple releases new iPhone with advanced AI camera."},
    {"id": "t2", "text": "Python 3.12 introduces massive performance upgrades."},
    {"id": "t3", "text": "Google announces new breakthroughs in quantum computing."}
]


dataset_sports = [
    {"id": "s1", "text": "Real Madrid wins the Champions League final."},
    {"id": "s2", "text": "LeBron James scores 40 points in Lakers victory."},
    {"id": "s3", "text": "The Olympic committee approves new track and field rules."}
]

tech_collection = client.get_or_create_collection(
    name="technology_data", 
    embedding_function=embedding_func
)

sports_collection = client.get_or_create_collection(
    name="sports_data", 
    embedding_function=embedding_func
)

print("Embedding and storing datasets...")

tech_collection.add(
    ids=[item["id"] for item in dataset_tech],
    documents=[item["text"] for item in dataset_tech]
)

sports_collection.add(
    ids=[item["id"] for item in dataset_sports],
    documents=[item["text"] for item in dataset_sports]
)
print("Data successfully stored in Vector Database!\n")

query_1 = "programming languages and software updates"
print(f"Querying Tech DB for: '{query_1}'")
tech_results = tech_collection.query(
    query_texts=[query_1],
    n_results=1 
)
print(f"Match Found: {tech_results['documents'][0][0]}\n")

query_2 = "Basketball game highlights"
print(f"Querying Sports DB for: '{query_2}'")
sports_results = sports_collection.query(
    query_texts=[query_2],
    n_results=1
)
print(f"Match Found: {sports_results['documents'][0][0]}")