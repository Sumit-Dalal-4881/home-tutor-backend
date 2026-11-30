"""
Facilitates LLM calls.
"""
import os
from typing import Type, TypeVar, Optional, List
from groq import Groq
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv, dotenv_values
# from google import genai
# from google.genai import types
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_ollama import ChatOllama

# Loading the .env file
load_dotenv()

SchemaT = TypeVar("SchemaT", bound=BaseModel)

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def _invoke_with_fallback(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    context: str,
    output_schema: Type[SchemaT],
    temperature: float = 0.3,
) -> SchemaT:
    llm = ChatGroq(
        model=model_name,
        temperature=temperature,
        api_key=os.environ.get("GROQ_API_KEY"),
    )
    structured_llm = llm.with_structured_output(output_schema, method="json_schema")
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Context:\n{context}\n\nPrompt:\n{user_prompt}"),
    ]
    return structured_llm.invoke(messages)


def call_groq_structured(
    user_prompt: str,
    system_prompt: str,
    context: str,
    output_schema: Type[SchemaT],
    primary_model: str = os.environ.get("PRIMARY_LLM_MODEL"),
    backup_model: str = os.environ.get("SECONDARY_LLM_MODEL"),
    temperature: float = 0.2,
) -> SchemaT:
    try:
        return _invoke_with_fallback(
            model_name=primary_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            context=context,
            output_schema=output_schema,
            temperature=temperature,
        )
    except Exception as err:
        print(f"[Groq] {primary_model} failed ({err}), using {backup_model}...")
        return _invoke_with_fallback(
            model_name=backup_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            context=context,
            output_schema=output_schema,
            temperature=temperature,
        )

def llm_call_sys_usr_prompt_with_schema_local(model_name, sys_prompt, context_txt, usr_prompt, pydantic_schema):
    """
    Method to call Qwen model with system and user prompt
    and returning result in the specified expected output format
    """
    # 1. Initialize ChatOllama explicitly targeting your Qwen model
    # Adjust your local model name string if it matches 'qwen3:4b-instruct' or 'qwen3:4b'
    llm = ChatOllama(
        model=model_name, 
        temperature=0.1,    # Strict factual alignment
        top_p=0.9,          # Limits token distribution to high-probability options
        # num_ctx=4096,       # Optimized memory sandbox for your 16GB RAM
        options={
            "num_predict": 10000,  # Strict limit on response length to save CPU cycles
        }
    )

    # 2. Enforce Output Structure using the native json_schema method
    # This enforces structural decoding on Qwen via Ollama's API.
    structured_llm = llm.with_structured_output(pydantic_schema, method="json_schema")

    # 3. Construct the Prompt Template
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system", 
            sys_prompt
        ),
        (
            "user", 
            "Context Document:\n{context}\n\nQuestion: {question}"
        )
    ])

    # 4. Build and invoke the chain
    rag_chain = prompt_template | structured_llm

    print(f"Processing document analysis via {model_name} locally...")
    try:
        result = rag_chain.invoke({
            "context": context_txt,
            "question": usr_prompt
        })

        # Print out parsed Pydantic object elements
        return result

    except Exception as e:
        print(f"An execution error occurred: {e}")
        print("Tip: If the schema fails to compile, ensure your local Ollama application is updated to the latest version.")
