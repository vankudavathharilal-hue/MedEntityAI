"""Optional original public NCBI Disease Corpus import (document-level splits).
Uses official PubTator archives, no remote Python code executed."""
import io, json, zipfile, urllib.request
from src.data import ROOT, bio, SPLITS

BASE="https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/"
FILES={"train":"NCBItrainset_corpus.zip","validation":"NCBIdevelopset_corpus.zip","test":"NCBItestset_corpus.zip"}

def parse_pubtator(text):
    docs=[]
    normalized=text.replace("\r\n","\n").strip()
    for block in normalized.split("\n\n"):
        if not block.strip(): continue
        fields={}; anns=[]; pmid=None
        for line in block.splitlines():
            if not line.strip(): continue
            if "|t|" in line or "|a|" in line:
                key, kind, content=line.split("|",2)
                if pmid and key!=pmid: raise ValueError("Mixed article IDs")
                pmid=key; fields[kind]=content
            else:
                row=line.split("\t")
                if len(row)<5 or row[0]!=pmid: raise ValueError(f"Unexpected annotation: {line}")
                anns.append((int(row[1]),int(row[2]),row[3]))
        text=fields["t"]+" "+fields["a"]
        for a,b,mention in anns:
            if text[a:b]!=mention: raise ValueError(f"{pmid}: mention offset mismatch {a}:{b}")
        doc={"id":pmid,"text":text,"spans":sorted({(a,b) for a,b,_ in anns})}
        bio(doc)
        docs.append(doc)
    return docs

def main():
    output=ROOT/"data/raw/ncbi"; output.mkdir(parents=True,exist_ok=True)
    all_docs={}
    for split in SPLITS:
        req=urllib.request.Request(BASE+FILES[split],headers={"User-Agent":"MedEntityAI educational corpus importer"})
        with urllib.request.urlopen(req,timeout=120) as response:
            archive=zipfile.ZipFile(io.BytesIO(response.read()))
        candidates=[n for n in archive.namelist() if n.lower().endswith((".txt",".pubtator")) and not n.startswith("__MACOSX/")]
        if len(candidates)!=1: raise ValueError(f"Unexpected archive members: {candidates}")
        raw=archive.read(candidates[0])
        try: raw=raw.decode("utf-8-sig")
        except UnicodeDecodeError: raw=raw.decode("latin-1")
        all_docs[split]=parse_pubtator(raw)
        print(split,len(all_docs[split]),"documents")
    for split, docs in all_docs.items():
        (output/f"{split}.jsonl").write_text("".join(json.dumps(d,ensure_ascii=False)+"\n" for d in docs),encoding="utf-8")
    from src.data import load
    load("ncbi")
    print("NCBI corpus imported and validated.")
if __name__=="__main__": main()
