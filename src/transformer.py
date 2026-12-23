"""Optional biomedical transformer. Requires requirements-transformer.txt.
First-subtoken supervision; dynamic chunks, exact-span evaluation."""
import argparse, copy, json
import pandas as pd
from src.data import ROOT, LABELS, bio, tokenize, spans_from_bio, load
from src.evaluate import evaluate

MODEL_ID="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
MODEL_DIR=ROOT/"models/biomedbert"

def batches(tokenizer, words, labels=None, max_length=256):
    # Determine safe word boundaries before running the tokenizer; no document truncation.
    start=0
    while start<len(words):
        end=min(start+96,len(words))
        while True:
            encoded=tokenizer(words[start:end],is_split_into_words=True,truncation=False)
            if len(encoded["input_ids"])<=max_length: break
            if end-start<=1: raise ValueError("Single word exceeds model window")
            end=start+max(1,(end-start)//2)
        word_ids=encoded.word_ids()
        first=[]; previous=None
        for i,idx in enumerate(word_ids):
            if idx is not None and idx!=previous: first.append(i)
            previous=idx
        if len(first)!=end-start: raise ValueError("Tokenizer lost a word")
        if labels is not None:
            y=[-100]*len(word_ids)
            for i,k in enumerate(first): y[k]=LABELS.index(labels[start+i])
            encoded["labels"]=y
        yield dict(encoded),first
        start=end

def extract_transformer(model, tokenizer, text, device):
    import torch
    toks=tokenize(text); tags=[]
    model.eval()
    with torch.inference_mode():
        for encoded,first in batches(tokenizer,[t[0] for t in toks]):
            x={k:torch.tensor([v],device=device) for k,v in encoded.items()}
            p=model(**x).logits.argmax(-1)[0].cpu().tolist()
            tags.extend(LABELS[p[i]] for i in first)
    return [{"entity":text[a:b],"start":a,"end":b,"label":"DISEASE"} for a,b in spans_from_bio(toks,tags)]

def main(dataset,epochs,batch_size,track):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer,AutoModelForTokenClassification,DataCollatorForTokenClassification,set_seed
    if epochs<1 or batch_size<1: raise ValueError("Positive epochs and batch size required")
    set_seed(42)
    docs=load(dataset)
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,use_fast=True)
    model=AutoModelForTokenClassification.from_pretrained(MODEL_ID,num_labels=3,id2label=dict(enumerate(LABELS)),label2id={v:k for k,v in enumerate(LABELS)})
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    samples=[encoded for doc in docs["train"] for toks,tags in [bio(doc)] for encoded,_ in batches(tokenizer,[t[0] for t in toks],tags)]
    loader=DataLoader(samples,batch_size=batch_size,shuffle=True,collate_fn=DataCollatorForTokenClassification(tokenizer))
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-5)
    mlflow=None
    if track:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///"+(ROOT/"mlflow.db").as_posix())
        mlflow.set_experiment("MedEntityAI transformer")
        mlflow.start_run(run_name=MODEL_ID.split("/")[-1])
        mlflow.log_params({"dataset":dataset,"epochs":epochs,"batch_size":batch_size,"base_model":MODEL_ID})
    best=-1.; history=[]
    try:
        for epoch in range(1,epochs+1):
            model.train(); total=0.
            for i,x in enumerate(loader):
                optimizer.zero_grad()
                loss=model(**{k:v.to(device) for k,v in x.items()}).loss
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step(); total+=loss.item()
                if (i+1)%20==0: print(f"Epoch {epoch}, batch {i+1}/{len(loader)}",flush=True)
            m,_=evaluate(docs["validation"],lambda t:extract_transformer(model,tokenizer,t,device))
            row={"epoch":epoch,"train_loss":total/len(loader),**m}; history.append(row)
            print(row,flush=True)
            if mlflow: mlflow.log_metrics({"validation_f1":m["f1"],"train_loss":row["train_loss"]},step=epoch)
            if m["f1"]>best:
                best=m["f1"]; MODEL_DIR.mkdir(parents=True,exist_ok=True)
                model.save_pretrained(MODEL_DIR,safe_serialization=True); tokenizer.save_pretrained(MODEL_DIR)
        model=AutoModelForTokenClassification.from_pretrained(MODEL_DIR,local_files_only=True).to(device)
        metrics,rows=evaluate(docs["test"],lambda t:extract_transformer(model,tokenizer,t,device))
        result={"dataset":dataset,"model":"BiomedBERT fine-tuned","split":"test",**metrics}
        (MODEL_DIR/"metadata.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        for folder in ["reports","powerbi"]:
            (ROOT/folder).mkdir(exist_ok=True)
            pd.DataFrame(history).to_csv(ROOT/folder/"transformer_validation.csv",index=False)
            pd.DataFrame([result]).to_csv(ROOT/folder/"transformer_test_metrics.csv",index=False)
            pd.DataFrame(rows,columns=["document_id","mention","start","end","result"]).to_csv(ROOT/folder/"transformer_test_entities.csv",index=False)
        if mlflow: mlflow.log_metrics({"test_"+k:v for k,v in metrics.items()})
        print(json.dumps(result,indent=2))
    finally:
        if mlflow: mlflow.end_run()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",choices=["demo","ncbi"],default="ncbi");p.add_argument("--epochs",type=int,default=3);p.add_argument("--batch-size",type=int,default=4);p.add_argument("--mlflow",action="store_true")
    a=p.parse_args();main(a.data,a.epochs,a.batch_size,a.mlflow)
