"""
Step 1 - Create a Pinecone index with an integrated embedding model.
Step 2 - Chunk the AtlasMart knowledge base three different ways.
Step 3 - Upsert each strategy's chunks into its own namespace, as plain
         text records. Pinecone embeds them automatically -- this script
         never calls an embedding API directly.

Run with:  python src/build_index.py
"""
from pinecone import Pinecone

from config import CLOUD, DATA_FILE, EMBEDDING_MODEL, INDEX_NAME, PINECONE_API_KEY, REGION
from chunking import STRATEGIES


def ensure_index(pc: Pinecone) -> str:
    """Create the index (with Pinecone's hosted embedding model attached)
    if it doesn't already exist, and return its host."""
    if not pc.has_index(INDEX_NAME):
        print(f"Creating index '{INDEX_NAME}' with embedding model '{EMBEDDING_MODEL}'...")
        pc.create_index_for_model(
            name=INDEX_NAME,
            cloud=CLOUD,
            region=REGION,
            embed={
                # "text" is the field name Pinecone's embedding step reads;
                # field_map points it at our "chunk_text" record field.
                "model": EMBEDDING_MODEL,
                "field_map": {"text": "chunk_text"},
            },
        )
    else:
        print(f"Index '{INDEX_NAME}' already exists, reusing it.")

    return pc.describe_index(INDEX_NAME)["host"]


def build_records(strategy_name: str, chunks: list) -> list:
    records = []
    for i, chunk in enumerate(chunks):
        records.append({
            "_id": f"{strategy_name}-{i:03d}",
            "chunk_text": chunk,
            "chunking_strategy": strategy_name,
            "chunk_index": i,
        })
    return records


def main() -> None:
    pc = Pinecone(api_key=PINECONE_API_KEY)
    host = ensure_index(pc)
    index = pc.Index(host=host)

    with open(DATA_FILE, encoding="utf-8") as f:
        document_text = f.read()

    for strategy_name, chunk_fn in STRATEGIES.items():
        chunks = chunk_fn(document_text)
        records = build_records(strategy_name, chunks)

        print(f"[{strategy_name}] {len(records)} chunks -> namespace '{strategy_name}'")
        # upsert_records sends plain text; Pinecone embeds it with the
        # model configured on the index and stores the resulting vector.
        index.upsert_records(namespace=strategy_name, records=records)

    print("\nDone.")


if __name__ == "__main__":
    main()
