from fastapi import FastAPI
from pydantic import BaseModel
from rag_workflow import run_rag

app = FastAPI(title="Medical RAG Assistant") # type: ignore


class ChatRequest(BaseModel):
    query: str
    chunk_size: int = 256
    chunk_overlap: int = 50
    llm_type: str = "qwen"
    embed_type: str = "bge"
    vector_type: str = "chroma"
    similarity_cutoff: float = 0.4
    use_refine: bool = True
    show_refs: bool = True


@app.post("/chat")
def chat(req: ChatRequest):
    return run_rag(**req.dict())
