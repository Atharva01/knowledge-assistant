from functools import lru_cache

from langchain_chroma import Chroma

from app import settings
from app.embeddings import get_embeddings


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """The one place that knows about the storage backend. Created once per process."""
    return Chroma(
        collection_name=settings.COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=settings.CHROMA_PATH,
        # only applied when the collection is first created; changing it later means deleting chroma_db/
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
