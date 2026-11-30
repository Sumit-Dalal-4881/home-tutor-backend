from pydantic import BaseModel, Field
from typing import List
from pathlib import Path
from dotenv import load_dotenv, dotenv_values

# Loading the .env file
load_dotenv()

class QuestionRequest(BaseModel):
    session_id: str
    question: str
    chat_history: list

class SessionRequest(BaseModel):
    session_id: str

class SessionEndRequest(BaseModel):
    session_id: str
    files_loaded: list
    chat_summary: str

class SpeakRequest(BaseModel):
    text: str
    session_id: str

class SessionCreate(BaseModel):
    kid_name: str

class SummarizeChat(BaseModel):
    session_id: str
    chat_history: list
    files: list

# the Structured Output Schema
KidsFriendlyAnalysis = {
    "type": "object",
    "properties": {
        "is_grounded_in_doc": {
            "type": "boolean",
            "description": "True if the answer comes ONLY from the provided text, False if missing.",
        },
        "kid_explanation": {
            "type": "string",
            "description": "A simplified version of the answer using analogies appropriate for an 8-10 year old.",
        },
    },
    "required": ["is_grounded_in_doc", "kid_explanation"],
    "additionalProperties": False,
}

# 1. Define the Pydantic Schema for Structured Output
class KidFriendlyAnalysis(BaseModel):
    is_grounded_in_doc: bool = Field(description="True if the answer comes ONLY from the provided text, False if missing.")
    kid_explanation: str = Field(description="A simplified version of the answer using analogies appropriate for an 8-10 year old.")
    # core_answer: str = Field(description="The primary factual response to the question.")
    # fun_fact: str = Field(description="One interesting or engaging fact derived from the text related to this topic.")
