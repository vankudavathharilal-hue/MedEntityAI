# Power BI dashboard
Open Power BI Desktop > Get Data > Text/CSV. Import documents.csv, entities.csv, model_comparison.csv, test_metrics.csv, test_entities.csv. Use separate visuals for test vs validation. No relationships needed for basic visuals. Optional join documents[document_id] to entities[document_id] one-to-many; test_entities documents also match test documents.

Cards: test_metrics[F1] (field is lowercase f1), precision, recall; documents count; test error counts. Format decimals as percentages only if labeled as scores.
Charts:
- Clustered columns: model_comparison[model] vs f1, precision, recall (validation).
- Stacked columns: documents[split] vs SUM(entities) and SUM(tokens) in separate charts.
- Bar: test_entities[result] vs COUNTROWS(test_entities).
- Table: test_entities[mention], [result], [document_id], [start], [end].
- Slicer: documents[split] on corpus page.

DAX examples:
Documents = COUNTROWS(documents)
Entity Mentions = SUM(documents[entities])
Test F1 = MAX(test_metrics[f1])
False Positives = CALCULATE(COUNTROWS(test_entities), test_entities[result] = "FP")
False Negatives = CALCULATE(COUNTROWS(test_entities), test_entities[result] = "FN")

Optional transformer CSVs appear only after actual training. Label dataset (demo or ncbi) and split prominently. The included scores are small fictional demo scores. No medical conclusions. Save locally as MedEntityAI.pbix; CSVs and instructions are included, not a prebuilt .pbix.
