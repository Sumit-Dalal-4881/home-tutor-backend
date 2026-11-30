from pydantic import BaseModel, Field
from typing import List
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
import time


start_time = time.perf_counter()

# 1. Define the Pydantic Schema for Structured Output
class KidFriendlyAnalysis(BaseModel):
    is_grounded_in_doc: bool = Field(description="True if the answer comes ONLY from the provided text, False if missing.")
    core_answer: str = Field(description="The primary factual response to the question.")
    kid_explanation: str = Field(description="A simplified version of the answer using analogies appropriate for an 8-10 year old.")
    fun_fact: str = Field(description="One interesting or engaging fact derived from the text related to this topic.")
    key_vocabulary: List[str] = Field(description="List of 2-3 advanced words from the text defined simply.")

# 2. Initialize the Local ChatOllama Model with Parameters
# Setting low temperature and top_p keeps it strictly tied to your document.
llm = ChatOllama(
    # model="llama3.2",
    # model="phi3.5",
    model="qwen3:4b",
    # model="gemma2:2b",
    temperature=0.1,
    top_p=0.9
)

# 3. Enforce the Output Structure onto the LLM
# This natively binds the Pydantic schema to the model execution.
structured_llm = llm.with_structured_output(KidFriendlyAnalysis)

# 4. Construct a LangChain Chat Prompt Template
# This manages the System Prompt and injects context/question safely.
prompt_template = ChatPromptTemplate.from_messages([
    (
        "system", 
        """You are an expert document analysis assistant specializing in elementary education.
        Please make sure to not miss any part of the question and cover each part in core answer and kid centric lucid explanation as well.
        Your responses must be strictly grounded in the provided document context. Do not invent facts."""
    ),
    (
        "user", 
        "Context Document:\n{context}\n\nQuestion: {question}"
    )
])

# 5. Connect the Prompt and the Structured LLM into a Chain (LCEL)
rag_chain = prompt_template | structured_llm

# 6. Execute the Chain with your Text Data
sample_document_context = """
The James Webb Space Telescope (JWST) is a giant space observatory launched in December 2021. 
It features a primary mirror spanning 6.5 meters covered in a microscopically thin layer of real gold, 
which helps it reflect infrared light from the earliest stars in the universe. JWST orbits the Sun 
at a unique location called the Second Lagrange Point (L2), roughly 1.5 million kilometers away from Earth. 
Because it detects heat signatures, it must be kept extremely cold, operating at minus 233 degrees Celsius.
"""

user_query = "How far away is the telescope, and why does it have gold on it?"

print("Processing document analysis via LangChain...")
result = rag_chain.invoke({
    "context": sample_document_context,
    "question": user_query
})

# 7. Print the resulting Python object directly
# LangChain parses the JSON directly into a Pydantic object for you!
print("\n--- Core Answer ---")
print(result.core_answer)

print("\n--- Kid Explanation ---")
print(result.kid_explanation)

print("\n--- Fun Fact ---")
print(result.fun_fact)

print("\n--- Vocab Words ---")
print(result.key_vocabulary)

end_time = time.perf_counter()

print(f"⏱️ Execution Time: {end_time - start_time:.2f} seconds")