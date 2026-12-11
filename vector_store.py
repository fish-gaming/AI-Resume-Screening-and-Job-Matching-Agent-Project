# takes the cleaned Document chunks from resume_processor.py,
# converts them into numerical embeddings using HuggingFaceEmbeddings,
# stores them in ChromaDB, and searches them by semantic similarity.

# put comments all along the program to make it easier to present and show what is going on.

from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_PERSIST_DIR = "./chroma_db"
DEFAULT_COLLECTION_NAME = "resumes"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings(model_name = DEFAULT_EMBED_MODEL): # making this a function makes every other file uses the same embedding model
    return HuggingFaceEmbeddings(model_name = model_name)


# embed resume chunks and save them in a ChromaDB collection
def build_vector_store(chunks, embeddings, persist_directory = DEFAULT_PERSIST_DIR, collection_name = DEFAULT_COLLECTION_NAME, reset = True):
    
    # stop empty lists before chroma tries to insert zero vectors
    if not chunks:
        raise ValueError("cannot build vector store from an empty chunk list (build_vector_store)")

    # can chose to save to disk or run in memory
    if persist_directory is not None: # added None stuff for experiments.py
        persist_path = Path(persist_directory)
        persist_path.mkdir(parents = True, exist_ok = True) # creates a directory if it is missing
        persist_str = str(persist_path) # change Path object to a string for chroma
    else:
        persist_str = None
    
    # wipes resumes from previous runs so nothing duplicates
    if reset:
        existing_store = Chroma(collection_name = collection_name, embedding_function = embeddings, persist_directory = persist_str)
        existing_store.delete_collection()

    # for every Document chunk from resume_processor.py run embedding on page content and save it and the metadata for it into ChromaDB
    return Chroma.from_documents(documents = chunks, embedding = embeddings, collection_name = collection_name, persist_directory = persist_str)
        

# load a vector store that already exists
def load_vector_store(embeddings, persist_directory = DEFAULT_PERSIST_DIR, collection_name = DEFAULT_COLLECTION_NAME):
    
    persist_path = Path(persist_directory)    
    # checks if ./chroma_db exists on disk
    if not persist_path.exists():
        raise FileNotFoundError(f"ChromaDB directory not found: {persist_path}, build the vector store first (load_vector_store)")
    
    # reconnects to the embedded collection on the disk without rerunning ollama or huggingface on the resumes 
    return Chroma(collection_name = collection_name, embedding_function = embeddings, persist_directory = str(persist_path))


# run a semantic similarity search and return (Document, distance_score) pairs
def search_resumes(vector_store, query, top_k = 5):
    cleaned_query = query.strip()
    
    if not cleaned_query or top_k <= 0: # dont send blank queries to the embeding model
        return []
    
    total_chunks = vector_store._collection.count() # check how many chunk vectors are stored in chromadb
    if total_chunks == 0:
        return []
    
    k = min(top_k, total_chunks) # if someone uploads a resume with 3 chunks, make top_k 3

    return vector_store.similarity_search_with_score(cleaned_query, k=k) # embeds cleaned_query with the same embedding model, 
                                                                        # compares it against all stored resume vectors, 
                                                                        # and returns the closest matches (distance).


# return total stored chunks plus sorted candidate IDs and source filenames
def get_collection_stats(vector_store):
    
    total_chunks = vector_store._collection.count()
    
    if total_chunks == 0: # if no chunks return nothing 
        return {"total_chunks": 0, "candidate_ids": [], "sources": []} 
    
    raw_data = vector_store._collection.get(include = ["metadatas"]) # fetches only the metadata dictionaries stored in ChromaDB 
    metadatas = raw_data.get("metadatas") or []                     # without pulling all the raw text or embedding floats
    
    candidate_id_set = set()
    source_set = set()
    
    for meta in metadatas:
        if not meta:
            continue
        if "candidate_id" in meta:
            candidate_id_set.add(meta["candidate_id"])
        if "source" in meta:
            source_set.add(meta["source"])
    
    # going to use these for the sidebar on streamlit
    return {"total_chunks": total_chunks, "candidate_ids": sorted(candidate_id_set), "sources": sorted(source_set)} 
