import os
import shutil
from pathlib import Path
from langchain_community.document_loaders import PyPDFium2Loader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from google import genai
from google.genai import types
from typing import Type, TypeVar, Optional, List, Union, overload, Any

# from langchain_ollama import OllamaEmbeddings
# from langchain_chroma import Chroma
# import gc
from db.db_dml import clear_session, load_rag_kb, get_matching_doc

load_dotenv()
gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

def load_update_kb(file_path = None, session_id = None, session_type = "CLOUD"):
    """
    Function to insert and update (clean slate) to knowledge base
    Creates a temp knowledge base for each session and deletes it after session completion
    """
    if file_path:
        # Process the PDF
        text_slices = load_and_process_pdf(Path(file_path))
    # elif os.getenv('PDF_PATH').exists():
    #     # Process the PDF
    #     text_slices = load_and_process_pdf(os.getenv('PDF_PATH'))
    else:
        print(f"Error: File Should be given for Knowledge base creation")
    
    ## load PDF to vectorDB/ KB
    if session_type == "CLOUD":
        build_cloud_knowledge_base(text_slices, session_id, Path(file_path).name)
    else: # for local chroma db - functionality discontinued
        # Ensure Vector DB local folders exist
        if session_id:
            # vector_db_path = os.getenv('VECTOR_DIR') + session_id
            vector_db_path = os.getenv('VECTOR_DIR').format(session_id = session_id)
        else:
            # vector_db_path = os.getenv('VECTOR_DIR')
            vector_db_path = os.getenv('TEMP_DIR') + "/chroma_db"
        Path(vector_db_path).mkdir(parents=True, exist_ok=True)
        # build_local_knowledge_base(text_slices, VECTOR_DIR, embed_model, overwrite=True)
        build_local_knowledge_base(text_slices, Path(vector_db_path), os.getenv('embed_model'))
    
    print(f"DB updated successfully with file {file_path}")

def build_cloud_knowledge_base(chunks, session_id, file_name, overwrite=False):
    """Embeds chunks via Gemini and bulk-inserts them into Supabase pgvector."""
    # Converting input text to expected format from langgraph doc to string as expected
    if isinstance(chunks, list):
        clean_chunks = [_to_clean_str(c) for c in chunks if c is not None and _to_clean_str(c).strip()]

    embeddings = get_embeddings(clean_chunks)
    
    if overwrite:
        clear_session(session_id)
        print(f"🗑️ Cleaned up existing memory for Session: {session_id}")

    # Adding the document to the RAG
    load_rag_kb(session_id, file_name, clean_chunks, embeddings, False)

def load_and_process_pdf(pdf_path: Path) -> list:
    """
    Loads an NCERT PDF chapter and splits it into child chunks 
    optimized for visual layout text structures.
    """
    print(f"📖 Reading structural layout of: {pdf_path.name}")
    
    # 1. Load the PDF page by page (this module still have some text alignement issues mixing the order due to image seems like), tried 2 other as well, it is still bit better.
    loader = PyPDFium2Loader(str(pdf_path))
    pages = loader.load()
    
    # 2. Split text strategically
    # Because kid layouts jump between paragraphs and image captions, 
    # small chunks with a moderate overlap work best.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,       # ~170-210 words per block
        chunk_overlap=180,     # Preserves context balance between pages
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = text_splitter.split_documents(pages)
    print(f"🧩 Transformed {len(pages)} pages into {len(chunks)} contextual text slices.")
    return chunks

def build_local_knowledge_base(chunks, db_storage_path, embed_model, overwrite=False):
    """
    Converts text chunks into mathematical vectors using Ollama 
    and indexes them inside a local Chroma Vector DB on your D drive.
    """
    print(f"🧠 Initializing local text embedding model {embed_model} ...")
    
    # Use the lightweight local Ollama embeddings wrapper
    embeddings = OllamaEmbeddings(model=embed_model)

    
    print(f"💾 Saving indexing matrix to vector database directory: {db_storage_path}")

    if overwrite:
        if os.path.exists(db_storage_path):
            shutil.rmtree(db_storage_path)
            print(f"🗑️ Cleaned up old database directory at: {db_storage_path}")

    # Initialize or update the local database on disk
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(db_storage_path)
    )
    
    print("✅ Indexing complete. Knowledge base successfully generated.")

    # deleting the vector object created
    del vector_db
    gc.collect()

def _to_clean_str(item: Any) -> str:
    if hasattr(item, "page_content"):
        return str(item.page_content)
    return str(item)

def get_embeddings(text: Union[str, List[str]], is_query: bool = False, output_dimensionality: int = 768,) -> Union[List[float], List[List[float]]]:
    """Generates a 768-dim vector using Gemini's free text-embedding-004."""
    if isinstance(text, list) and len(text) == 0:
        return []

    # print("debug point 1.0")
    # print(type(text[0]), text[0])
    task_type = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
    result = gemini_client.models.embed_content(
        model=os.environ.get("EMBEDDING_MODEL"),
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=output_dimensionality,
        ),
    )

    if isinstance(text, list):
        return [list(emb.values) for emb in result.embeddings]
    
    return list(result.embeddings[0].values)

def retrieve_from_knowledge_base(session_id: str, question: str, top_k: int = 3):
    "Embeds the student's question and retrieves top matching chunks from Supabase RAG stored"
    question_vector = get_embeddings(question, is_query=True)
    matched_docs = get_matching_doc(question_vector, session_id, top_k)
    return matched_docs

def retrieve_from_knowledge_base_local(db_storage_path, embed_model, question, filter_dict = None, top = 2):
    """Function to Retrieve from a Chroma DB folder"""
    # 1. Re-initialize the same embedding model used during ingestion
    embeddings = OllamaEmbeddings(model=embed_model)

    # 3. Load the existing vector database from the disk
    # Note: Do NOT use .from_documents() here, as that creates a new database
    vector_db = Chroma(
        persist_directory = str(db_storage_path),
        embedding_function = embeddings
    )

    if filter_dict == {}:
        filter_dict = None

    # Pull top 2 most matching sections from the textbook
    matched_docs = vector_db.similarity_search(question, k=top, filter=filter_dict)

    del vector_db
    gc.collect()

    return matched_docs

# Example execution layout for testing this module independently
if __name__ == "__main__":
    # Configure your paths pointing to your D drive
    load_update_kb()
