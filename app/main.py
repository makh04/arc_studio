
from fastapi import FastAPI

from app.LLM.reasoning import router as reasoning_router

app = FastAPI()
app.include_router(reasoning_router)

@app.get("/")
def read_root():
    return {"message": "FastAPI is running"}
