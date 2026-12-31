"""Central place for pipeline configuration, loaded from environment variables."""
import os
from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable '{name}'. "
            f"Copy .env.example to .env and fill it in."
        )
    return value


PINECONE_API_KEY = _require("PINECONE_API_KEY")
INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "atlasmart-retail-kb")
CLOUD = os.environ.get("PINECONE_CLOUD", "aws")
REGION = os.environ.get("PINECONE_REGION", "us-east-1")

# multilingual-e5-large: a Pinecone-hosted embedding model (1024 dims,
# max 507 input tokens). Multilingual, which fits this lab's French/English
# retail content. Pinecone embeds text automatically on upsert/search --
# no separate embedding API call, no OpenAI key needed.
EMBEDDING_MODEL = "multilingual-e5-large"

DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "atlasmart_knowledge_base.md")
