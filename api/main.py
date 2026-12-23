from functools import lru_cache
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.data import ROOT
from src.ner import extract

app=FastAPI(title="MedEntityAI educational extraction API")
class Input(BaseModel):
    text: str=Field(min_length=1,max_length=12000)
@lru_cache
def bundle():
    return joblib.load(ROOT/"models/ner.joblib")
@app.get("/health")
def health():
    return {"ready":(ROOT/"models/ner.joblib").exists()}
@app.post("/extract")
def predict(body:Input):
    b=bundle()
    return {"dataset":b["dataset"],"model":b["model_name"],"entities":extract(b["model"],body.text),"notice":"Research extraction only, not diagnosis."}
