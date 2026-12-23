"""Original fictional research-style sentences, annotated by explicit brackets.
Not medical advice, not patient records, not a benchmark."""
import json, re
from src.data import ROOT, SPLITS, bio

EXAMPLES = {
"train": [
"Researchers examined [[breast cancer]] in a retrospective cohort.",
"The paper reports a new assay for [[lung cancer]].",
"Variants were investigated in [[cystic fibrosis]].",
"An expression profile was compared in [[diabetes mellitus]] and controls.",
"The review discusses [[asthma]] and airway inflammation.",
"The study focuses on [[Parkinson disease]] in a laboratory model.",
"Several studies described [[Alzheimer disease]] and cognitive changes.",
"We examined proteins associated with [[colorectal cancer]].",
"The methods were applied to [[ovarian cancer]] samples.",
"Associations with [[rheumatoid arthritis]] were explored.",
"A registry of [[multiple sclerosis]] was reviewed.",
"Researchers analyzed [[Crohn disease]] in a research dataset.",
"The cohort included subjects with [[hypertension]].",
"The article reviews [[hepatitis B]] and viral mechanisms.",
"Sequence variants associated with [[sickle cell disease]] were catalogued.",
"Investigators described [[Huntington disease]] in a model system.",
"Chromosomal findings in [[acute myeloid leukemia]] were analyzed.",
"Gene activity was studied in [[chronic kidney disease]].",
"The report describes biomarkers for [[heart failure]].",
"Imaging features of [[pulmonary fibrosis]] were examined.",
"The analysis compared [[type 2 diabetes]] and [[obesity]].",
"A cohort of [[prostate cancer]] was described alongside controls.",
"Transcripts linked to [[melanoma]] were measured.",
"The study examines [[epilepsy]] and its genetic associations.",
"Records related to [[celiac disease]] were analyzed.",
"Clinical research literature on [[systemic lupus erythematosus]] was surveyed.",
"Expression signatures of [[pancreatic cancer]] were compared.",
"The dataset contains mentions of [[tuberculosis]] and [[pneumonia]].",
"Samples from [[ulcerative colitis]] were compared with controls.",
"Several variants in [[Duchenne muscular dystrophy]] were reported.",
"Cellular changes in [[glioblastoma]] were examined.",
"Researchers compared [[acute lymphoblastic leukemia]] and [[lymphoma]].",
"The paper considers the genetics of [[hemophilia]].",
"The trial protocol mentions [[osteoarthritis]] as an inclusion criterion.",
"Evidence regarding [[migraine]] was summarized.",
"An association with [[psoriasis]] was explored.",
"Breast tissue was collected for a molecular analysis.",
"The authors extracted RNA and performed quality control.",
"Statistical analyses used an independent validation cohort.",
"A laboratory instrument measured protein concentrations.",
"Investigators reported a comparison of two algorithms.",
"The abstract contains no disease mention.",
"The lung tissue sample was stored for later analysis.",
"Cells were cultured under standardized conditions.",
"Data quality varied across the available records.",
"The authors included age and sampling date as covariates.",
"Protein expression was measured in a synthetic model.",
"The paper summarizes assay calibration and reliability.",
],
"validation": [
"An independent team analyzed genomic findings in [[breast cancer]].",
"Two articles explored [[type 2 diabetes]] and [[hypertension]].",
"The report concerns [[chronic obstructive pulmonary disease]].",
"Genetic associations with [[familial hypercholesterolemia]] were assessed.",
"The review covers [[pancreatic cancer]] and several pathways.",
"The authors describe molecular markers of [[multiple sclerosis]].",
"Researchers examined [[acute promyelocytic leukemia]].",
"An assay was evaluated using samples for [[asthma]] research.",
"Sequencing methods were compared across three laboratories.",
"The trial protocol excluded records with missing values.",
"The authors measured kidney tissue protein concentrations.",
"A new imaging algorithm was validated on simulated images.",
],
"test": [
"The article compares [[lung cancer]] and [[colorectal cancer]] transcriptomes.",
"Variants in a study of [[cystic fibrosis]] were recorded.",
"The review summarizes evidence for [[amyotrophic lateral sclerosis]].",
"Several mechanisms linked to [[pulmonary arterial hypertension]] were discussed.",
"Investigators examined molecular profiles in [[acute myeloid leukemia]].",
"The dataset describes research on [[ulcerative colitis]].",
"Published abstracts on [[renal cell carcinoma]] were screened.",
"Two papers compared [[Parkinson disease]] with [[Alzheimer disease]].",
"A new model was evaluated against two existing approaches.",
"Lung and kidney tissue samples were catalogued.",
"The research team released a reproducible analysis script.",
"Laboratory staff calibrated an imaging device before collection.",
]
}

def main():
    for split in SPLITS:
        docs=[]
        for idx, marked in enumerate(EXAMPLES[split]):
            parts=[]; spans=[]; pos=0; prev=0
            for m in re.finditer(r"\[\[(.*?)\]\]", marked):
                prefix=marked[prev:m.start()]; parts.append(prefix); pos+=len(prefix)
                phrase=m.group(1); parts.append(phrase); spans.append([pos,pos+len(phrase)])
                pos+=len(phrase); prev=m.end()
            parts.append(marked[prev:])
            doc={"id": f"demo-{split}-{idx:03}", "text": "".join(parts), "spans":spans}
            bio(doc); docs.append(doc)
        out=ROOT/"data"/"raw"/"demo"/f"{split}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(d,ensure_ascii=False)+"\n" for d in docs), encoding="utf-8")
if __name__=="__main__": main()
