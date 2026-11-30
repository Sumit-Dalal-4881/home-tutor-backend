from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import os, uuid, copy
from pydantic import BaseModel, Field
from typing import List
from pathlib import Path
from dotenv import load_dotenv, dotenv_values
import numpy as np
import io
import time
import tempfile, shutil
import logging
import sys
# from pprint import pprint 
# from pydub import AudioSegment

from utils.llm_helper import llm_call_sys_usr_prompt_with_schema_local, call_groq_structured
from utils.document_processor import load_update_kb, retrieve_from_knowledge_base
from db.db_dml import log_session, log_message, delete_only_session_not_msg, clear_session
from utils.audio_helper import synthesize_speech_mp3, text_2_audio, transcribe_audio_bytes, decode_audio_to_text_hybrid, test_audio_io, record_helper, speak_text

#importing all the models
from models import QuestionRequest, SessionRequest, SessionEndRequest, SpeakRequest, SessionCreate, SummarizeChat, KidFriendlyAnalysis

# setting the basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("home_tutor")

# Loading the .env file
load_dotenv()

app = FastAPI()

# Allow local Vite/React origins by default, plus any extra origins via env var (comma-separated)
default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
extra_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
allowed_origins = list(dict.fromkeys(default_origins + extra_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins, # Allows your React app to connect smoothly
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global memory buffer to let React track asynchronous loop status if needed
SESSION_STATE = {"transcription": "", "answer": "", "is_processing": False}
chat_history = []

def answer_student_question(question, chat_history, session_id = None):
    """Function to Question to knowledge base"""
    # Retrieving the Data from the KB (Knowledge Base)
    print(f"\n🔍 Testing Similarity Search for: {question}")
    if session_id:
        matched_docs = retrieve_from_knowledge_base(session_id, question)
        # matched_docs = retrieve_from_knowledge_base(Path(os.getenv('VECTOR_DIR').format(session_id=session_id)), os.getenv('embed_model'), question, filter_dict=dict(os.getenv('filter_dict')))
    else:
        matched_docs = []
        print(f"\n🔍 No Session shared hence no matched context")

    document_context = ""
    for idx, doc in enumerate(matched_docs):
        document_context = document_context + doc + '\n\n'

    # Adding chat history to context
    document_context = document_context + "\n\n This is recent chat history :- " + str(chat_history) + "\n\n"

    # Getting the System Tutor prompt relative to the file
    BASE_DIR = Path(__file__).resolve().parent
    PROMPT_PATH = BASE_DIR / "prompts" / os.getenv('TUTOR_PROMPT_FILENAME')
    tutor_sys_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    # Calling LLM
    # question_answer = llm_call_sys_usr_prompt_with_schema(os.getenv('model_name'), tutor_sys_prompt, document_context, question, KidFriendlyAnalysis)
    question_answer = call_groq_structured(
        user_prompt=question,
        system_prompt=tutor_sys_prompt,
        context=document_context,
        output_schema=KidFriendlyAnalysis,
    )

    return question_answer

@app.get("/bot-status")
def get_status():
    return SESSION_STATE

@app.post("/api/create_session")
async def create_session_(req: SessionCreate):
    """creating the session id"""
    session_id_ = req.kid_name + "_" + str(uuid.uuid4())
    log_session("insert", session_id_, "", "", 0, "Start", "")
    print(f"Session Created with ID - {session_id_}")
    return {"session_id": session_id_}

@app.post("/api/chat_summary")
async def summarize_chats(req: SummarizeChat):
    """Function to summarize the latest chats in the session"""
    # time keeper
    start_time = time.perf_counter()
    log_message(req.session_id, "User", "chat_summary", 0)

    chat_summary = answer_student_question("Please summarize the chats done in the session so far and return the precise chat summary of chats done so far only", req.chat_history)
    ai_response = chat_summary.kid_explanation
    print(f"Chat Summary is {ai_response}")
    print("files loaded -- ", req.files)

    # Chat time Keeper
    end_time = time.perf_counter()
    chat_time = round(end_time - start_time, 2)
    print(f"⏱️ Summary Execution Time: {chat_time} seconds")
    # Adding AI response to DB
    log_message(req.session_id, "AI", ai_response, chat_time)

    return {"chat_summary": ai_response}

@app.post("/api/clear_session")
async def clear_session_(req: SessionEndRequest):
    """
    API to clear all the session data
    uploaded files &
    chat history
    """
    # Updating the Session End details in the DB
    log_session("update", req.session_id, ";".join(req.files_loaded), "", 0, "End", req.chat_summary)

    # clearing the temp session created from RAG tables
    clear_session(req.session_id)

@app.post("/api/ask")
async def ask_llm(req: QuestionRequest):
    """
    Function takes the question and chat history (last 3 chats or based on config may be) and responds to Question
    """
    start_time = time.perf_counter()

    SESSION_STATE["transcription"] = req.question
    # Adding User Question to DB
    log_message(req.session_id, "User", req.question, 0)
    
    # Calling Brain of the Answers 
    question_answer = answer_student_question(req.question, req.chat_history, req.session_id)
    print(f"\nAnswer Grounded in text document ? = {question_answer.is_grounded_in_doc}")

    if question_answer.is_grounded_in_doc == False:
        ai_response = "Sorry, Answer not found in the document shared"
    else:
        ai_response = question_answer.kid_explanation

    SESSION_STATE["answer"] = ai_response

    chat_history = copy.deepcopy(req.chat_history)

    ## Appending to rolling chat history
    chat_history.append(f"User : {req.question}")
    chat_history.append(f"AI Response : {ai_response}")

    # Keeping max 3 chats at a time
    if len(chat_history) > int(os.getenv('MAX_CHAT_IN_CONTEXT')) * 2:
        chat_history.pop(0)
        chat_history.pop(0)

    # Chat time Keeper
    end_time = time.perf_counter()
    chat_time = round(end_time - start_time, 2)
    print(f"⏱️ Chat Execution Time: {chat_time} seconds")
    # Adding AI response to DB
    log_message(req.session_id, "AI", ai_response, chat_time)

    SESSION_STATE["is_processing"] = False
    return {"answer": ai_response, "chat_history": chat_history}

@app.post("/api/speak")
async def speak_answer(req: SpeakRequest):
    """Function for taking the text and converting that to audio file"""
    # temp_speech_file = os.getenv('TEMP_SPEECH_FILE').format(session_id = req.session_id)
    # Path(temp_speech_file).parent.mkdir(parents=True, exist_ok=True)
    # function to create the speech file (.mp3)
    # text_2_audio(req.text, temp_speech_file)
    # return FileResponse(
        #     path = temp_speech_file,
        #     media_type = "audio/mpeg",  # audio/mpeg handles standard MP3 files
        #     filename = "speech.mp3"
        # )

    try:
        audio_bytes_mp3 = await synthesize_speech_mp3(req.text)
        return Response(
            content=audio_bytes_mp3,
            media_type="audio/mpeg",
            headers={"Content-Disposition": 'inline; filename="speech.mp3"'},
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS synthesis failed: {e}")


# async def listen_2_question(req: SessionRequest):
@app.post("/api/listen")
async def listen_2_question(
    audio: UploadFile = File(...), session_id: str = Form(...)
    ):
    """
    Function gets Audio from UI and transcribes it
    """
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    filename = audio.filename or "question.webm"
    question, mode_used = transcribe_audio_bytes(audio_bytes=audio_bytes, filename=filename)

    return {"transcription": question}

    # try:

        # 1. Save the uploaded .webm file temporarily
        # webm_path = None
        # with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as temp_webm:
        #     shutil.copyfileobj(audio.file, temp_webm)
        #     webm_path = temp_webm.name

        # 2. Convert .webm to .wav
        # wav_path = os.getenv("TEMP_LISTEN_FILE").format(session_id = session_id)
        # Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
        # sound = AudioSegment.from_file(webm_path, format="webm")
        # sound.export(wav_path, format="wav")

        # 3. Call your existing function with the .wav path
        # question, mode_used = decode_audio_to_text_hybrid(wav_path)
        # Copying Audio file to expected 
        # question, mode_used = record_helper()

        # return {"transcription": question}

    # finally:
        # 4. Clean up both temporary files
        # if webm_path and os.path.exists(webm_path):
            # os.remove(webm_path)
        # if wav_path and os.path.exists(wav_path):
        #     os.remove(wav_path)

@app.get("/api/get_ads")
async def publish_adds():
    """
    Method to return the adds to the screen
    """
    add_list = [{
      "message": '🚀 Explore LLM concepts by linkinig them with movies',
      "url": 'https://example.com/courses/ai-engineering',
      "icon": '💡',
      "interval": 20000,
    },
    {
      "message": '📚 Master Cloud Architecture & GCP Dataproc Pipelines',
      "url": 'https://example.com/courses/gcp-cloud',
      "icon": '☁️',
      "interval": 16000,
    }]

    return {"ads": add_list}

@app.post("/api/ingest-rag")
async def ingest_rag(file: UploadFile = File(...), mode: str = Form(...), session_id: str = Form(...)):
    # 1. Enforce PDF validation on backend
    if file.content_type != "application/pdf" and not file.filename.lower().endswith('.pdf'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF documents are allowed."
        )
    
    try:
        # 2. Save the uploaded stream to a temporary local file 
        # (PyPDFium2Loader requires a physical file path string)
        suffix = Path(file.filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            tmp_path = tmp_file.name

        try:
            # 3. Updating the knowledge base with PDF data
            loader = load_update_kb(tmp_path, session_id)
        finally:
            # 4. Clean up the temp file from disk immediately after reading
            Path(tmp_path).unlink(missing_ok=True)
        
        return {"status": "success", "message": f"Ingested {file.filename} via {mode} approach."}
    
    except Exception as e:
        raise HTTPException(
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing the PDF: {str(e)}"
        )

@app.post("/api/voice-query")
def run_voice_query():
    SESSION_STATE["is_processing"] = True
    # Session ID
    session_id = str(uuid.uuid4())
    log_session(session_id, os.getenv('PDF_PATH'), "NCERT Book", 0)
    print(f"Your Session ID: {session_id}")
    
    # 1. CALL YOUR EXISTING FUNCTION HERE: e.g., text = your_record_and_stt_function()
    question, mode_used = record_helper()
    SESSION_STATE["transcription"] = question

    start_time = time.perf_counter()
    # Adding User Question to DB
    log_message(session_id, "User", question, 0)
    
    # 2. CALL YOUR EXISTING RAG / LLM HERE: e.g., reply = query_llm_with_rag(text)
    # Calling Brain of the Answers 
    question_answer = answer_student_question(question, chat_history)
    SESSION_STATE["answer"] = question_answer.kid_explanation
    
    # 3. CALL YOUR PYGAME PLAYBACK HERE: e.g., your_pygame_speak_function(reply)
    speak_text(question_answer.kid_explanation)

    ## Appending to rolling chat history
    chat_history.append(f"User : {question}")
    chat_history.append(f"AI Response : {question_answer.kid_explanation}")
    
    # Keeping max 3 chats at a time
    if len(chat_history) > int(os.getenv('MAX_CHAT_IN_CONTEXT')) * 2:
        chat_history.pop(0)
        chat_history.pop(0)

    # Chat time Keeper
    end_time = time.perf_counter()
    chat_time = round(end_time - start_time, 2)
    print(f"⏱️ Chat Execution Time: {chat_time} seconds")
    # Adding AI response to DB
    log_message(session_id, "AI", question_answer.kid_explanation, chat_time)

    SESSION_STATE["is_processing"] = False
    return {"transcription": question, "answer": question_answer.kid_explanation}

if __name__ == "__main__":
    import uvicorn
    # This runs the server on http://localhost:8000
    uvicorn.run(app, host="127.0.0.1", port=8000)