"""Exact-span micro metrics; an entity is correct only if both offsets match."""
def evaluate(docs, predict):
    tp=fp=fn=0; rows=[]
    for doc in docs:
        gold=set(map(tuple,doc["spans"]))
        pred={(r["start"],r["end"]) for r in predict(doc["text"])}
        tp+=len(gold&pred); fp+=len(pred-gold); fn+=len(gold-pred)
        for a,b in sorted(gold|pred):
            rows.append({"document_id":doc["id"],"mention":doc["text"][a:b],"start":a,"end":b,
                         "result":"TP" if (a,b) in gold&pred else "FP" if (a,b) in pred else "FN"})
    p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
    return {"precision":p,"recall":r,"f1":2*p*r/(p+r) if p+r else 0.,"tp":tp,"fp":fp,"fn":fn,"documents":len(docs)},rows
