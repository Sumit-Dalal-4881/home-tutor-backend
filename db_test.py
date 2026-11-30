"""
The db_test Application code for testing the db functionalities
"""
import os
from pprint import pprint 
from pathlib import Path
from dotenv import load_dotenv, dotenv_values
import time
from db.db_setup import init_db
from db.db_dml import log_session, log_message, get_chat_history, delete_session, clear_all_data

# Loading the .env file
load_dotenv()

# ==========================================
# Example Usage
# ==========================================
if __name__ == "__main__":
    # Initialize the database
    # init_db()
    
    # Define a test session
    current_session = "session_abc_123"
    # created the session
    log_session("insert", current_session, "", "", 0, "Start", "")
    print(f"created the session {current_session}")

    # Update the session
    log_session("update", current_session, ";".join(["trail_1.pdf", "trail_2.pdf"]), "", 0, "End", "trail chat_summary")
    print(f"Updated the session {current_session}")

    # Simulate a quick chat turn
    print("Saving messages...")
    log_message(current_session, "User", "Hello! Can you remember this message?", 0)
    log_message(current_session, "AI", "Yes, I will store this permanently in your local DB.", 10)
    
    # Fetch and display the history to prove it works
    print("\n--- Retrieving Chat History ---")
    history = get_chat_history(current_session)
    for sender, content, timestamp, chat_time_sec in history:
        print(f"[{timestamp}] {sender.upper()}: {content} : time : {chat_time_sec}")
