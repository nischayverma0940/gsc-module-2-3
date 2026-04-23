# Bias Detection Platform - Monolith

Production-ready FastAPI monolith for the full bias detection pipeline (Module 2 + Module 3).

## Folder Structure

```text
monolith/
  __init__.py
  app.py
  ml_utils.py
  models.py
```

## Run

```bash
pip install -r requirements.txt
uvicorn monolith.app:app --port 8020 --reload
```

## Endpoints

- `POST /select_bias`
- `POST /suggest_bias`
- `POST /bias_risk`
- `POST /discover_hidden_bias`
- `POST /analyze_clusters`
- `POST /explain_clusters`
- `POST /registry`
- `POST /prioritize_bias`
- `POST /generate_combinations`
- `POST /orchestrate_pipeline`
- `POST /run_pipeline`
- `GET /health`

`/run_pipeline` and `/orchestrate_pipeline` both execute the full end-to-end workflow.

## Shared Dataset Contract

```json
{
  "X": [{"gender": "F", "region": "North", "age": 32}],
  "Y": [1],
  "B_user": [],
  "B_suggested": [],
  "B_hidden": [],
  "metadata": {
    "column_types": {"gender": "categorical", "age": "numeric"},
    "target_type": "binary"
  }
}
```

You can now send this dataset in either form:

1) Wrapped (recommended):

```json
{
  "dataset": {
    "X": [...],
    "Y": [...],
    "B_user": [],
    "B_suggested": [],
    "B_hidden": [],
    "metadata": {}
  }
}
```

2) Flat (your original form, now supported):

```json
{
  "X": [...],
  "Y": [...],
  "B_user": [],
  "B_suggested": [],
  "B_hidden": [],
  "metadata": {}
}
```

Note: use valid JSON values (`null`), not bare `NaN` tokens.

## Pipeline Request

```json
{
  "dataset": {
    "X": [{"gender": "F", "region": "North", "age": 32}],
    "Y": [1],
    "B_user": [],
    "B_suggested": [],
    "B_hidden": [],
    "metadata": {"column_types": {"gender": "categorical"}, "target_type": "binary"}
  },
  "user_bias_columns": ["gender", "region"],
  "config": {
    "top_k_suggested": 5,
    "clustering_algorithm": "kmeans",
    "n_clusters": 3,
    "eps": 0.5,
    "min_samples": 5,
    "top_n_hidden": 3,
    "combination_depth": 2,
    "risk_weights": {"w1": 0.4, "w2": 0.4, "w3": 0.2}
  }
}
```

## `POST /select_bias`

Request:

```json
{
  "dataset": {
    "X": [{"Sex": "female", "Embarked": "S", "Pclass": 1}],
    "Y": [1],
    "B_user": [],
    "B_suggested": [],
    "B_hidden": [],
    "metadata": {"target_type": "binary"}
  },
  "bias_columns": ["Sex", "Embarked"]
}
```

Response:

```json
{
  "B_user": ["Embarked", "Sex"],
  "validated_columns": ["Sex", "Embarked"]
}
```

## `POST /suggest_bias` (Mutual Information)

Uses `sklearn.feature_selection.mutual_info_classif`.

Request:

```json
{
  "dataset": {
    "X": [{"Sex": "female", "Embarked": "S", "Pclass": 1}],
    "Y": [1],
    "B_user": [],
    "B_suggested": [],
    "B_hidden": [],
    "metadata": {"target_type": "binary"}
  },
  "top_k": 5
}
```

## Other Standalone APIs (minimum payloads)

### `POST /bias_risk`

```json
{
  "dataset": {"X": [{"Sex": "female", "Age": 38}], "Y": [1], "B_user": [], "B_suggested": [], "B_hidden": [], "metadata": {}},
  "features": ["Sex", "Age"],
  "weights": {"w1": 0.4, "w2": 0.4, "w3": 0.2}
}
```

### `POST /discover_hidden_bias`

```json
{
  "dataset": {"X": [{"Sex": "female", "Age": 38}], "Y": [1], "B_user": [], "B_suggested": [], "B_hidden": [], "metadata": {}},
  "algorithm": "kmeans",
  "n_clusters": 3,
  "eps": 0.5,
  "min_samples": 5,
  "top_n_hidden": 3
}
```

### `POST /analyze_clusters`

```json
{
  "dataset": {"X": [{"Sex": "female", "Age": 38}], "Y": [1], "B_user": [], "B_suggested": [], "B_hidden": [], "metadata": {}},
  "cluster_labels": [0],
  "y_pred": [1]
}
```

### `POST /explain_clusters`

```json
{
  "dataset": {"X": [{"Sex": "female", "Age": 38}], "Y": [1], "B_user": [], "B_suggested": [], "B_hidden": [], "metadata": {}},
  "cluster_labels": [0],
  "top_n": 5
}
```

### `POST /registry`

```json
{
  "B_user": ["Sex"],
  "B_suggested": ["Pclass"],
  "B_hidden": ["Age"]
}
```

### `POST /prioritize_bias`

```json
{
  "risk_scores": {"Sex": 0.64, "Pclass": 0.41, "Age": 0.29},
  "registry_biases": ["Sex", "Pclass", "Age"]
}
```

### `POST /generate_combinations`

```json
{
  "dataset": {"X": [{"Sex": "female", "Age": 38}], "Y": [1], "B_user": [], "B_suggested": [], "B_hidden": [], "metadata": {}},
  "candidate_biases": ["Sex", "Age"],
  "max_depth": 2
}
```

## Why CSV Path Is Not Used Directly

This backend accepts structured JSON payloads (already loaded data), not file paths.  
If your upstream service gives CSV, convert CSV -> JSON first and send JSON to these endpoints.  
Also ensure JSON nulls are valid (`null`), not literal `NaN` tokens.

Response:

```json
{
  "B_suggested": ["Embarked", "Pclass", "Sex"],
  "ranked_scores": {"Sex": 0.31, "Pclass": 0.27, "Embarked": 0.22}
}
```

## Pipeline Response (shape)

```json
{
  "B_user": ["gender", "region"],
  "B_suggested": ["age", "gender", "region"],
  "bias_risk_scores": [
    {
      "feature": "gender",
      "correlation": 0.32,
      "imbalance": 0.11,
      "missing_gap": 0.01,
      "risk": 0.174
    }
  ],
  "B_hidden": ["age", "gender", "region"],
  "cluster_labels": [0, 1, 2, 0],
  "cluster_distribution": {"0": 2, "1": 1, "2": 1},
  "cluster_disparity": {"accuracy_gap": 0.3, "precision_gap": 0.2, "recall_gap": 0.4},
  "cluster_metrics": [
    {"cluster": 0, "size": 2, "accuracy": 1.0, "precision": 1.0, "recall": 1.0}
  ],
  "cluster_explanations": [
    {
      "cluster": 0,
      "top_features": {"region": 0.31, "gender": 0.29, "age": 0.2},
      "summary": "Cluster 0 has 2 rows; key features ['region', 'gender', 'age']; representative values {...}."
    }
  ],
  "bias_registry": {
    "user_selected": ["gender", "region"],
    "suggested": ["age", "gender", "region"],
    "hidden": ["age"],
    "all_biases": ["age", "gender", "region"]
  },
  "prioritized_biases": [
    {"feature": "gender", "risk": 0.64},
    {"feature": "region", "risk": 0.41}
  ],
  "bias_combinations": [
    {"combination": ["gender", "region"], "intersectional_risk": 0.56, "support": 12}
  ]
}
```
