"""
The main app code for calling the Application
"""
import os, uuid
from pprint import pprint 
from utils.llm_helper import llm_call_sys_usr_prompt_with_schema
from utils.document_processor import load_update_kb, retrieve_from_knowledge_base
from db.db_dml import create_session, log_message, delete_only_session_not_msg
from utils.audio_helper import speak_text, record_helper, test_audio_io
from pydantic import BaseModel, Field
from typing import List
from pathlib import Path
from dotenv import load_dotenv, dotenv_values
import numpy as np
import io
import time

# Loading the .env file
load_dotenv()

# 1. Define the Pydantic Schema for Structured Output
class KidFriendlyAnalysis(BaseModel):
    is_grounded_in_doc: bool = Field(description="True if the answer comes ONLY from the provided text, False if missing.")
    kid_explanation: str = Field(description="A simplified version of the answer using analogies appropriate for an 8-10 year old.")
    # core_answer: str = Field(description="The primary factual response to the question.")
    # fun_fact: str = Field(description="One interesting or engaging fact derived from the text related to this topic.")

def answer_student_question(question, chat_history):
    """Function to Question to knowledge base"""
    # Retrieving the Data from the KB (Knowledge Base)
    print(f"\n🔍 Testing Similarity Search for: {question}")
    matched_docs = retrieve_from_knowledge_base(Path(os.getenv('VECTOR_DIR')), os.getenv('embed_model'), question, filter_dict=dict(os.getenv('filter_dict')))

    document_context = ""
    for idx, doc in enumerate(matched_docs):
        document_context = document_context + doc.page_content + '\n\n'
        # printing all Doc metadata ..
        # for key, value in doc.metadata.items():
        #     print(f"Metadata\n\n  🔹 {key}: {value}")
        #print(f"\n[Match {idx+1}] (Source File {doc.metadata.get('source', 'Unknown')}):")
        #print(doc.page_content)

    # Adding chat history to context
    document_context = document_context + "\n\n This is recent chat history :- " + str(chat_history) + "\n\n"

    # 3. Connect to your existing Qwen chat history chain
    # The retriever will pull the best chunks and inject them directly into the context window!

    tutor_sys_prompt = Path(os.getenv('system_prompt')).read_text(encoding="utf-8")

    # Calling LLM
    question_answer = llm_call_sys_usr_prompt_with_schema(os.getenv('model_name'), tutor_sys_prompt, document_context, question, KidFriendlyAnalysis)

    return question_answer

def student_QnA_handler(session_id):
    """
    Function to Handle QnA of a session
    """
    chat_history = []
    try:
        while True:
            question = input("\n👶 Ask a question - can type directly \n\t -to speak type record \n or type 'quit' to exit: ")
            #print("Chat History -- ", chat_history)
            if question.lower() == 'quit':
                print("Thanks for your great chat!!")
                break
            elif question.lower() == "record":
                transcribed_text, mode_used = record_helper()
                if transcribed_text.startswith("["):
                    speak_text("Sorry, I didn't catch that. Could you please try recording again?")
                    continue
                question = transcribed_text
                
            start_time = time.perf_counter()
            # Adding AI response to DB
            log_message(session_id, "User", question, 0)

            # Calling Brain of the Answers 
            question_answer = answer_student_question(question, chat_history)
            print(f"\nQuestion : {question}\n Answer: \n")
            pprint(dict(question_answer))

            # Speaks the Answer to kid
            speak_text(question_answer.kid_explanation)

            ## Appending to rolling chat history
            chat_history.append(f"User : {question}")
            chat_history.append(f"AI Response : {question_answer.kid_explanation}")

            # Keeping max 3 chats at a time
            if len(chat_history) > int(os.getenv('max_chat_in_context')) * 2:
                chat_history.pop(0)
                chat_history.pop(0)

            # Chat time Keeper
            end_time = time.perf_counter()
            chat_time = round(end_time - start_time, 2)
            print(f"⏱️ Chat Execution Time: {chat_time} seconds")
            # Adding AI response to DB
            log_message(session_id, "AI", question_answer.kid_explanation, chat_time)

        return True
    except Exception as e:
        print(f"❌ An error occurred: {e}")
        return False

def main():
    """main function"""
    # time keeper
    session_start_time = time.perf_counter()

    # Session ID
    session_id = str(uuid.uuid4())
    print(f"Your Session ID: {session_id}")

    if os.getenv('update_kb') == 'Yes':
        load_update_kb()

    if os.getenv('question_kb') == 'Yes':
        # adding session details since going ahead with QnA
        create_session(session_id, os.getenv('PDF_PATH'), "NCERT Book", 0)
        # Calling QnA Session Agent
        chat_session = student_QnA_handler(session_id)

        if chat_session:
            # time keeper
            session_end_time = time.perf_counter()
            session_time = round(session_end_time - session_start_time, 2)
            print(f"⏱️ Session Execution Time: {session_time} seconds")
            # Updating session with execution time
            delete_only_session_not_msg(session_id)
            create_session(session_id, os.getenv('PDF_PATH'), "NCERT Book", session_time)

if __name__ == '__main__':
    main()
