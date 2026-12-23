import html, json, joblib, pandas as pd, streamlit as st
from src.data import ROOT
from src.ner import extract

st.set_page_config(page_title="MedEntityAI | Disease NER",page_icon="🧬",layout="wide")
st.title("MedEntityAI")
st.caption("Biomedical text research • Disease mention extraction")
st.info("Research prototype only. It does not diagnose, interpret clinical status, or recommend treatment. Do not enter personal medical records.")

@st.cache_resource
def bundle():
    return joblib.load(ROOT/"models/ner.joblib")

@st.cache_resource
def local_transformer():
    import torch
    from transformers import AutoTokenizer,AutoModelForTokenClassification
    from src.transformer import MODEL_DIR
    return AutoModelForTokenClassification.from_pretrained(MODEL_DIR,local_files_only=True).eval(),AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True)

if not (ROOT/"models/ner.joblib").exists():
    st.error("Train first: python -m src.train");st.stop()
model=bundle()
metrics=json.loads((ROOT/"reports/metrics.json").read_text())
choices=["Selected lightweight baseline"]
if (ROOT/"models/biomedbert/metadata.json").exists(): choices.append("Locally fine-tuned BiomedBERT")
with st.sidebar:
    st.header("Model")
    selected=st.radio("Inference engine",choices)
    st.caption("Only locally available, trusted model files are loaded.")
    st.write("Baseline training data:",model["dataset"])
if model["dataset"]=="demo":
    st.warning("Included demo: original fictional research-style sentences. Scores are only a smoke-test, not clinical or benchmark evidence.")
tabs=st.tabs(["Extract diseases","Model evaluation","Corpus analytics"])
with tabs[0]:
    content=st.text_area("Research text",value="The study compared breast cancer and lung cancer. Researchers also examined cystic fibrosis.",height=150,max_chars=12000)
    if st.button("Extract mentions",type="primary"):
        if selected.startswith("Locally"):
            try:
                from src.transformer import extract_transformer
                m,tok=local_transformer();entities=extract_transformer(m,tok,content,"cpu")
            except (ImportError,OSError) as e:
                st.error(f"Local transformer unavailable: {e}");st.stop()
        else:
            entities=extract(model["model"],content)
        st.metric("Mentions extracted",len(entities))
        chunks=[];cursor=0
        for ent in entities:
            a,b=ent["start"],ent["end"]
            chunks.append(html.escape(content[cursor:a]));chunks.append(f'<mark style="background:#99f6e4;color:#134e4a;border-radius:4px;padding:2px 4px">{html.escape(content[a:b])}</mark>');cursor=b
        chunks.append(html.escape(content[cursor:]))
        st.markdown('<div style="white-space:pre-wrap;line-height:2;border:1px solid #94a3b8;padding:16px;border-radius:10px">'+''.join(chunks)+'</div>',unsafe_allow_html=True)
        table=pd.DataFrame(entities,columns=["entity","start","end","label"])
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.download_button("Download entities CSV",table.to_csv(index=False),"entities.csv","text/csv")
with tabs[1]:
    st.subheader("Independent baseline test split")
    st.caption(f'{metrics["model"]} • {metrics["dataset"]} • {metrics["documents"]} documents')
    c=st.columns(3)
    for col,k in zip(c,["precision","recall","f1"]): col.metric(k.title(),f'{metrics[k]:.3f}')
    st.subheader("Validation comparison")
    comparison=pd.read_csv(ROOT/"reports/model_comparison.csv")
    st.bar_chart(comparison.set_index("model")[["precision","recall","f1"]])
    st.dataframe(comparison,hide_index=True,use_container_width=True)
    st.subheader("Test mentions and errors")
    st.dataframe(pd.read_csv(ROOT/"reports/test_entities.csv"),hide_index=True,use_container_width=True)
    if (ROOT/"reports/transformer_test_metrics.csv").exists():
        st.subheader("Locally trained BiomedBERT")
        st.dataframe(pd.read_csv(ROOT/"reports/transformer_test_metrics.csv"),hide_index=True)
with tabs[2]:
    st.subheader("Document-level split summary")
    docs=pd.read_csv(ROOT/"reports/documents.csv")
    st.bar_chart(docs.groupby("split")[["tokens","entities"]].sum())
    st.dataframe(docs,hide_index=True,use_container_width=True)
