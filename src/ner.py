"""Token-level model and train-only longest-match lexicon baseline."""
import re
from collections import Counter
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from src.data import tokenize, bio, spans_from_bio

def shape(word):
    return re.sub(r"[a-z]","x",re.sub(r"[A-Z]","X",re.sub(r"\d","d",word)))

def features(toks):
    words=[t[0] for t in toks]; results=[]
    for i,w in enumerate(words):
        low=w.lower()
        row={"word":low,"shape":shape(w),"upper":w.isupper(),"title":w.istitle(),"digit":w.isdigit(),"len":min(len(w),25)}
        for n in (2,3,4):
            row[f"prefix{n}"]=low[:n]; row[f"suffix{n}"]=low[-n:]
        for delta in (-2,-1,1,2):
            k=i+delta
            row[f"context{delta}"]=words[k].lower() if 0<=k<len(words) else "<EDGE>"
            row[f"shape{delta}"]=shape(words[k]) if 0<=k<len(words) else "<EDGE>"
        results.append(row)
    return results

def train_candidates(docs):
    x,y=[],[]; lex=set()
    for doc in docs:
        toks,tags=bio(doc); x.extend(features(toks)); y.extend(tags)
        for a,b in doc["spans"]:
            lex.add(tuple(t[0].lower() for t in tokenize(doc["text"][a:b])))
    lr=make_pipeline(DictVectorizer(),LogisticRegression(max_iter=300,class_weight="balanced",random_state=42))
    lr.fit(x,y)
    return {"Train-only lexicon":{"kind":"lexicon","terms":sorted(lex)},
            "Contextual BIO logistic regression":{"kind":"logistic","pipeline":lr}}

def predict_tags(model,toks):
    if not toks: return []
    if model["kind"]=="logistic":
        return list(model["pipeline"].predict(features(toks)))
    words=[t[0].lower() for t in toks]
    terms=set(tuple(t) for t in model["terms"]); maxlen=max(map(len,terms),default=0)
    tags=["O"]*len(words); i=0
    while i<len(words):
        size=next((n for n in range(min(maxlen,len(words)-i),0,-1) if tuple(words[i:i+n]) in terms),0)
        if size:
            tags[i]="B-DISEASE"; tags[i+1:i+size]=["I-DISEASE"]*(size-1); i+=size
        else: i+=1
    return tags

def extract(model,text):
    toks=tokenize(text)
    return [{"entity":text[a:b],"start":a,"end":b,"label":"DISEASE"}
            for a,b in spans_from_bio(toks,predict_tags(model,toks))]
