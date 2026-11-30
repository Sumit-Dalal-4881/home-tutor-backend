import os
import psycopg
from datetime import datetime
from dotenv import load_dotenv, dotenv_values
# import sqlite3

load_dotenv()

value_wild_card = "%s"
DATABASE_URL = os.getenv("SUPABASE_DB_URL")
# for local sqllite DB
# value_wild_card = "?"
# and uncomment conn variable in each section for sqlite3 and comment out psycopg

# print(f"DATABASE_URL : {DATABASE_URL}")

def log_session(dml_flag, session_id, files_loaded, files_description, session_time_sec, session_type, session_summary):
    """Starts a new chat session."""
    # conn = sqlite3.connect(os.getenv('DB_FILE_PATH'))
    conn = psycopg.connect(DATABASE_URL)
    cursor = conn.cursor()
    try:
        if dml_flag.lower() == 'insert':
            cursor.execute(
                f"INSERT INTO sessions (session_id, files_loaded, files_description, created_at, session_time_sec, session_type, session_summary, ended_at) VALUES ({value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card})",
                (session_id, files_loaded, files_description, datetime.now().isoformat(), session_time_sec, session_type, session_summary, None)
            )
        else: # to take care of updating session end details
            cursor.execute(
                f"UPDATE sessions set files_loaded = {value_wild_card}, files_description = {value_wild_card}, session_time_sec = {value_wild_card}, session_type = {value_wild_card}, session_summary = {value_wild_card}, ended_at = {value_wild_card}  where session_id = {value_wild_card}",
                (files_loaded, files_description, session_time_sec, session_type, session_summary, datetime.now().isoformat(), session_id)
            )
        conn.commit()
    except Exception as e:
        # Rollback the transaction if an error occurs so the connection doesn't get stuck
        conn.rollback()
        print(f"Database error: {e}")
    finally:
        conn.close()

def log_message(session_id, sender, content, chat_time_sec):
    """Saves a chat message to the history."""
    # conn = sqlite3.connect(os.getenv('DB_FILE_PATH'))
    conn = psycopg.connect(DATABASE_URL)
    cursor = conn.cursor()
    try:
        cursor.execute(
            f"INSERT INTO messages (session_id, sender, content, timestamp, chat_time_sec) VALUES ({value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card})",
            (session_id, sender, content, datetime.now().isoformat(), chat_time_sec)
        )
        conn.commit()
    except Exception as e:
        # Rollback the transaction if an error occurs so the connection doesn't get stuck
        conn.rollback()
        print(f"Database error: {e}")
    finally:
        conn.close()

def get_chat_history(session_id):
    """Retrieves all past messages for a specific session."""
    # conn = sqlite3.connect(os.getenv('DB_FILE_PATH'))
    conn = psycopg.connect(DATABASE_URL)
    cursor = conn.cursor()
    try:
        cursor.execute(
            f"SELECT sender, content, timestamp, chat_time_sec FROM messages WHERE session_id = {value_wild_card} ORDER BY timestamp ASC",
            (session_id,)
        )
        return cursor.fetchall()
    except Exception as e:
        print(f"Database error: {e}")
    finally:
        conn.close()

def load_rag_kb(session_id, file_name, chunks, embeddings, is_global = False):
    """ Loading the data to the RAG Vector DB """
    conn = psycopg.connect(DATABASE_URL)
    cursor = conn.cursor()
    try:
        for chunk, emb in zip(chunks, embeddings):
            cursor.execute(
                    f"""
                    INSERT INTO rag_documents (session_id, file_name, chunk_text, embedding, is_global, created_at)
                    VALUES ({value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card}, {value_wild_card})
                    """,
                    (session_id, file_name, chunk, emb, is_global, datetime.now().isoformat()),
                )
        conn.commit()
    except Exception as e:
        # Rollback the transaction if an error occurs so the connection doesn't get stuck
        conn.rollback()
        print(f"Database error: {e}")
    finally:
        conn.close()

def get_matching_doc(query_vec, session_id, top_k):
    """Function to get the matching documents from the RAG"""
    conn = psycopg.connect(DATABASE_URL)
    cursor = conn.cursor()
    try:
        rows = cursor.execute(
                f"SELECT file_name, chunk_text, similarity FROM home_tutor_match_rag_chunks({value_wild_card}::vector, {value_wild_card}, {value_wild_card})",
                (query_vec, session_id, top_k),
            ).fetchall()
        
        # return [f"[{r[0]}]: {r[1]}" for r in rows]
        return [r[1] for r in rows]
    except Exception as e:
        # Rollback the transaction if an error occurs so the connection doesn't get stuck
        conn.rollback()
        print(f"Database error: {e}")
    finally:
        conn.close()

def clear_session(session_id):
    """Wipe temporary session PDF chunks to keep memory clean"""
    conn = psycopg.connect(DATABASE_URL)
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            DELETE FROM rag_documents
            WHERE session_id = %s AND is_global = FALSE
            """,
            (session_id,),
        )
        conn.commit()
    except Exception as e:
        # Rollback the transaction if an error occurs so the connection doesn't get stuck
        conn.rollback()
        print(f"Database error: {e}")
    finally:
        conn.close()

def delete_session(session_id):
    """Deletes a specific session and all of its associated messages."""
    # conn = sqlite3.connect(os.getenv('DB_FILE_PATH'))
    conn = psycopg.connect(DATABASE_URL)
    cursor = conn.cursor()
    try:
        # 1. Delete all messages tied to this session first
        cursor.execute(f"DELETE FROM messages WHERE session_id = {value_wild_card}", (session_id,))
        
        # 2. Delete the session itself
        cursor.execute(f"DELETE FROM sessions WHERE session_id = {value_wild_card}", (session_id,))
        
        conn.commit()
        print(f"Successfully deleted session '{session_id}' and all its messages.")
    except Exception as e:
        # Rollback the transaction if an error occurs so the connection doesn't get stuck
        conn.rollback()
        print(f"Database error: {e}")
    finally:
        conn.close()

def delete_only_session_not_msg(session_id):
    """Deletes a specific session and all of its associated messages."""
    # conn = sqlite3.connect(os.getenv('DB_FILE_PATH'))
    conn = psycopg.connect(DATABASE_URL)
    cursor = conn.cursor()
    try:
        # Delete the session itself
        cursor.execute(f"DELETE FROM sessions WHERE session_id = {value_wild_card}", (session_id,))
        conn.commit()
    except Exception as e:
        # Rollback the transaction if an error occurs so the connection doesn't get stuck
        conn.rollback()
        print(f"Database error: {e}")
    finally:
        conn.close()

def clear_all_data():
    """Wipes all data from both tables completely (Leaves the tables empty)."""
    # conn = sqlite3.connect(os.getenv('DB_FILE_PATH'))
    conn = psycopg.connect(DATABASE_URL)
    cursor = conn.cursor()
    try:
        cursor.execute("DELETE FROM messages")
        cursor.execute("DELETE FROM sessions")
        conn.commit()
        print("All sessions and messages have been permanently deleted.")
    except Exception as e:
        # Rollback the transaction if an error occurs so the connection doesn't get stuck
        conn.rollback()
        print(f"Database error: {e}")
    finally:
        conn.close()
