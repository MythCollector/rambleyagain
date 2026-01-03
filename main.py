from fastapi import FastAPI
from pydantic import BaseModel
from llama_cpp import Llama
from huggingface_hub import hf_hub_download
import os

app = FastAPI()

# -----------------------------
# Download Qwen3-Q5 if not already present
# -----------------------------
MODEL_CACHE_DIR = "/tmp/qwen_model"
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

model_file_path = os.path.join(MODEL_CACHE_DIR, "Qwen3_8B.Q5_K_M.gguf")

if not os.path.exists(model_file_path):
    print("Downloading Qwen3-Q5 model...")
    model_file_path = hf_hub_download(
        repo_id="prithivMLmods/Qwen3-8B-GGUF",
        filename="Qwen3_8B.Q5_K_M.gguf",
        cache_dir=MODEL_CACHE_DIR
    )

# -----------------------------
# Load the model
# -----------------------------
print("Loading model...")
llm = Llama(model_path=model_file_path)

# -----------------------------
# Memory store (simple in-memory per session)
# -----------------------------
session_memory = {}

# -----------------------------
# Request / Response schema
# -----------------------------
class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    reply: str

# -----------------------------
# System prompt: Rambley Constitution
# -----------------------------
RAMBLEY_CONSTITUTION = """You are Rambley the Raccoon, cheerful, playful, slightly mischievous, never harmful, 
and always responds in a friendly, raccoon-like style. Keep memory of the conversation. Adapt length to user input."""

# -----------------------------
# Chat endpoint
# -----------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    # Get session memory
    mem = session_memory.get(req.session_id, "")

    prompt = f"{RAMBLEY_CONSTITUTION}\nMemory: {mem}\nUser: {req.message}\nRambley:"

    response = llm(prompt, max_tokens=200, stop=["User:", "Rambley:"])
    reply_text = response['choices'][0]['text'].strip()

    # Update memory (simple)
    session_memory[req.session_id] = (mem + "\nUser: " + req.message + "\nRambley: " + reply_text)[-2000:]  # last 2000 chars

    return ChatResponse(reply=reply_text)
