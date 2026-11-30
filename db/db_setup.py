import sqlite3
import os
from datetime import datetime

def init_db():
    """Creates the database and tables if they don't exist."""
    conn = sqlite3.connect(os.getenv('DB_FILE_PATH'))
    cursor = conn.cursor()
    
    # Create sessions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sessions ( 
        session_id TEXT PRIMARY KEY, 
        files_loaded TEXT, 
        files_description TEXT, 
        created_at TEXT, 
        session_time_sec INT , 
        session_type TEXT, 
        session_summary TEXT, 
        ended_at TEXT)
    ''')
    
    # Create messages table (linked to sessions)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS messages ( 
        message_id INTEGER PRIMARY KEY AUTOINCREMENT, 
        session_id TEXT, 
        sender TEXT, -- 'User' or 'AI' 
        content TEXT, 
        timestamp TEXT, 
        chat_time_sec INT, 
        FOREIGN KEY (session_id) REFERENCES sessions (session_id) )
    ''')
    
    cursor.execute("""
    -- 3. Fast Cosine Similarity Search (Searches both session temp PDFs + shared curriculum)
    CREATE OR REPLACE FUNCTION home_tutor_match_rag_chunks (
        query_embedding vector(768),
        target_session_id TEXT,
        match_count INT DEFAULT 3
    )
    RETURNS TABLE (
        id BIGINT,
        file_name TEXT,
        chunk_text TEXT,
        similarity FLOAT
    )
    LANGUAGE plpgsql
    AS $$
    BEGIN
        RETURN QUERY
        SELECT
            rag_documents.id,
            rag_documents.file_name,
            rag_documents.chunk_text,
            1 - (rag_documents.embedding <=> query_embedding) AS similarity
        FROM rag_documents
        WHERE rag_documents.session_id = target_session_id
        OR rag_documents.is_global = TRUE
        ORDER BY rag_documents.embedding <=> query_embedding
        LIMIT match_count;
    END;
    $$;
    """)
    conn.commit()
    conn.close()

## Supabase

# -- 1. Create sessions table
# CREATE TABLE IF NOT EXISTS public.sessions (
#     session_id TEXT PRIMARY KEY,
#     files_loaded TEXT,
#     files_description TEXT,
#     created_at TIMESTAMPTZ DEFAULT NOW(),
#     session_time_sec INTEGER,
#     session_type TEXT,
#     session_summary TEXT,
#     ended_at TIMESTAMPTZ
# );

# -- 2. Create messages table (linked to sessions)
# CREATE TABLE IF NOT EXISTS public.messages (
#     message_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
#     session_id TEXT REFERENCES public.sessions(session_id) ON DELETE CASCADE,
#     sender TEXT, -- 'User' or 'AI'
#     content TEXT,
#     timestamp TIMESTAMPTZ DEFAULT NOW(),
#     chat_time_sec INTEGER
# );

# -- 2. RAG Document Chunks Table (768 dimensions for Gemini text-embedding-004)
# CREATE TABLE IF NOT EXISTS rag_documents (
#     id BIGSERIAL PRIMARY KEY,
#     session_id TEXT REFERENCES public.sessions(session_id) ON DELETE CASCADE,
#     file_name TEXT,
#     chunk_text TEXT,
#     embedding vector(768),
#     is_global BOOLEAN DEFAULT FALSE, -- TRUE for Class 1-10 curriculum, FALSE for temp student PDFs
#     created_at TIMESTAMPTZ DEFAULT NOW()
# );