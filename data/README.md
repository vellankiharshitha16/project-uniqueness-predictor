# Reference Dataset Schema

Datasets uploaded to **Project Uniqueness Predictor** must be UTF-8 encoded CSV files.

## Required Columns

| Column | Required | Description |
| --- | --- | --- |
| `project_id` | Yes | Unique identifier for the reference project (e.g., `PRJ-001`). |
| `project_title` | Yes | Concise title of the reference project. |
| `project_abstract` | Yes | Technical abstract or summary describing the project scope and methods. |
| `overlap_label` | Optional | Ground-truth category or overlap class label. Required only if training the supervised classifier. |

## Notes on Supervised Classification

- **Similarity analysis** (TF-IDF + Cosine Similarity) works without `overlap_label`.
- **Supervised classification** requires valid, non-empty `overlap_label` values across at least **2 distinct classes**, with enough labeled samples per class to perform a stratified train/test split (minimum 12 labeled records and at least 4 records per class).
- Do not fabricate `overlap_label` values. If labeled data is not supplied, the supervised classifier remains disabled and displays an honest untrained status.

## Starter Reference Corpus

`starter_reference_projects.csv` contains a small set of unlabeled academic and engineering reference descriptions used to populate the initial reference table when the database is empty. It does not include `overlap_label` values.
