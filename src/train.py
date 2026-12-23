import argparse, json
import joblib, pandas as pd, sklearn, numpy, sys
from src.data import ROOT,load
from src.ner import train_candidates,extract
from src.evaluate import evaluate

def main(dataset="demo",tracking=False,sync_requirements=False):
    docs=load(dataset)
    for folder in ["models","reports","powerbi"]: (ROOT/folder).mkdir(exist_ok=True)
    mlflow=None
    if tracking:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///"+(ROOT/"mlflow.db").as_posix())
        mlflow.set_experiment("MedEntityAI baseline")
    candidates=train_candidates(docs["train"]); scores=[]
    for name,model in candidates.items():
        metrics,_=evaluate(docs["validation"],lambda t:extract(model,t))
        scores.append({"model":name,"dataset":dataset,**metrics})
        if mlflow:
            with mlflow.start_run(run_name=name+" validation"):
                mlflow.log_params({"dataset":dataset,"split":"validation","model":name})
                mlflow.log_metrics(metrics)
    winner=max(scores,key=lambda x:x["f1"])["model"]
    model=candidates[winner]
    metrics,errors=evaluate(docs["test"],lambda t:extract(model,t))
    bundle={"dataset":dataset,"model_name":winner,"model":model,"sklearn_version":sklearn.__version__}
    joblib.dump(bundle,ROOT/"models/ner.joblib",compress=3)
    result={"dataset":dataset,"model":winner,"split":"test",**metrics}
    (ROOT/"reports/metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    for d in ("reports","powerbi"):
        pd.DataFrame(scores).to_csv(ROOT/d/"model_comparison.csv",index=False)
        pd.DataFrame([result]).to_csv(ROOT/d/"test_metrics.csv",index=False)
        pd.DataFrame(errors,columns=["document_id","mention","start","end","result"]).to_csv(ROOT/d/"test_entities.csv",index=False)
    if mlflow:
        with mlflow.start_run(run_name="Selected baseline holdout"):
            mlflow.log_params({"dataset":dataset,"split":"test","model":winner})
            mlflow.log_metrics(metrics); mlflow.log_artifact(str(ROOT/"reports/metrics.json"))
            mlflow.log_artifact(str(ROOT/"models/ner.joblib"))
    if sync_requirements:
        (ROOT/"requirements.txt").write_text(f"numpy=={numpy.__version__}\npandas=={pd.__version__}\nscikit-learn=={sklearn.__version__}\njoblib=={joblib.__version__}\nstreamlit>=1.40,<2\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data",choices=["demo","ncbi"],default="demo"); p.add_argument("--mlflow",action="store_true"); p.add_argument("--sync-requirements",action="store_true")
    a=p.parse_args(); main(a.data,a.mlflow,a.sync_requirements)
