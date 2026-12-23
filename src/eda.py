import argparse, json
import pandas as pd
from src.data import ROOT, load, bio

def main(dataset="demo"):
    rows=[]; entities=[]; token_rows=[]
    for split,docs in load(dataset).items():
        for doc in docs:
            toks,tags=bio(doc)
            rows.append({"dataset":dataset,"split":split,"document_id":doc["id"],"tokens":len(toks),"entities":len(doc["spans"])})
            for a,b in doc["spans"]: entities.append({"dataset":dataset,"split":split,"document_id":doc["id"],"mention":doc["text"][a:b]})
            for (word,a,b),tag in zip(toks,tags): token_rows.append({"split":split,"document_id":doc["id"],"token":word,"start":a,"end":b,"tag":tag})
    for path in [ROOT/"reports",ROOT/"powerbi",ROOT/"data/processed"]: path.mkdir(exist_ok=True,parents=True)
    df=pd.DataFrame(rows)
    for folder in ["reports","powerbi"]:
        df.to_csv(ROOT/folder/"documents.csv",index=False)
        pd.DataFrame(entities,columns=["dataset","split","document_id","mention"]).to_csv(ROOT/folder/"entities.csv",index=False)
    pd.DataFrame(token_rows).to_csv(ROOT/"data/processed"/"bio_tokens.csv",index=False)
    print(df.groupby("split")[["tokens","entities"]].sum().to_string())

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data",choices=["demo","ncbi"],default="demo"); main(p.parse_args().data)
