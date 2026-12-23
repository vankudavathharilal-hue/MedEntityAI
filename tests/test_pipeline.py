import json,unittest,joblib
from src.data import ROOT,load,bio,spans_from_bio
from src.ner import extract,train_candidates
from src.evaluate import evaluate
from src.download_ncbi import parse_pubtator

class PipelineTests(unittest.TestCase):
    def test_dataset_roundtrip(self):
        docs=load("demo")
        for ds in docs.values():
            for doc in ds:
                toks,tags=bio(doc)
                self.assertEqual(spans_from_bio(toks,tags),[tuple(s) for s in doc["spans"]])
    def test_exact_match(self):
        d={"id":"x","text":"lung cancer","spans":[[0,11]]}
        m,_=evaluate([d],lambda t:[{"start":0,"end":4}])
        self.assertEqual((m["tp"],m["fp"],m["fn"],m["f1"]),(0,1,1,0))
    def test_empty_input(self):
        model=train_candidates(load("demo")["train"])
        for m in model.values(): self.assertEqual(extract(m,""),[])
    def test_pubtator_parser(self):
        d=parse_pubtator("123|t|lung cancer\n123|a|Research.\n123\t0\t11\tlung cancer\tSpecificDisease\tD123")
        self.assertEqual(d[0]["spans"],[(0,11)])
    def test_artifact(self):
        b=joblib.load(ROOT/"models/ner.joblib")
        m=json.loads((ROOT/"reports/metrics.json").read_text())
        self.assertEqual(b["dataset"],m["dataset"])
        self.assertEqual(b["model_name"],m["model"])
        text="We studied lung cancer."
        for r in extract(b["model"],text): self.assertEqual(text[r["start"]:r["end"]],r["entity"])
if __name__=="__main__":unittest.main()
