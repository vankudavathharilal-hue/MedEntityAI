# Data sources

**demo/**: 72 original fictional research-style sentences with manually marked disease spans (48 train, 12 validation, 12 test). They are included for offline reproducibility, not for benchmark or clinical claims. No patient information. Some disease names repeat across distinct texts, which makes a lexicon baseline useful. The small test sample cannot establish real-world performance.

**ncbi/** (optional, downloaded locally): official NCBI Disease Corpus: https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/ — original split of PubMed abstracts. NCBI public-domain notice: https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/disclaimer.html. Cite: Doğan RI, Leaman R, Lu Z. NCBI disease corpus: a resource for disease name recognition and concept normalization. Journal of Biomedical Informatics. 2014;47:1–10.

Run python -m src.download_ncbi. Parser validates exact mention offsets; if source format or annotations differ, it fails explicitly instead of silently changing labels. The actual download was not executed in the creation workspace. Raw corpus excluded from Git by default.
