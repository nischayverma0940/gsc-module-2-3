from collections import Counter
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from monolith.ml_utils import (
    encode_mixed_features,
    ensure_columns_exist,
    group_imbalance,
    missing_gap,
    mutual_info_scores,
    normalized_abs_corr,
    select_categorical_columns,
    to_dataframe,
    validate_lengths,
)
from monolith.models import BiasRegistry, RiskWeights, StructuredDataset

app = FastAPI(title="Bias Detection Monolith", version="1.0.0")
DATASET_KEYS = {"X", "Y", "B_user", "B_suggested", "B_hidden", "metadata"}


class PipelineConfig(BaseModel):
    top_k_suggested: int = 5
    clustering_algorithm: str = "kmeans"
    n_clusters: int = 3
    eps: float = 0.5
    min_samples: int = 5
    top_n_hidden: int = 3
    combination_depth: int = 2
    risk_weights: RiskWeights = RiskWeights()


class PipelineRequest(BaseModel):
    dataset: StructuredDataset
    user_bias_columns: list[str] = Field(default_factory=list)
    config: PipelineConfig = PipelineConfig()


class SelectBiasRequest(BaseModel):
    dataset: StructuredDataset
    bias_columns: list[str] = Field(default_factory=list)


class SelectBiasResponse(BaseModel):
    B_user: list[str]
    validated_columns: list[str]


class SuggestBiasRequest(BaseModel):
    dataset: StructuredDataset
    top_k: int = 5


class SuggestBiasResponse(BaseModel):
    B_suggested: list[str]
    ranked_scores: dict[str, float]


class BiasRiskRequest(BaseModel):
    dataset: StructuredDataset
    features: list[str] = Field(default_factory=list)
    weights: RiskWeights = RiskWeights()


class BiasRiskResponse(BaseModel):
    scores: list[dict[str, Any]]


class DiscoverHiddenBiasRequest(BaseModel):
    dataset: StructuredDataset
    algorithm: str = "kmeans"
    n_clusters: int = 3
    eps: float = 0.5
    min_samples: int = 5
    top_n_hidden: int = 3


class DiscoverHiddenBiasResponse(BaseModel):
    cluster_labels: list[int]
    cluster_distribution: dict[str, int]
    B_hidden: list[str]


class AnalyzeClustersRequest(BaseModel):
    dataset: StructuredDataset
    cluster_labels: list[int]
    y_pred: list[int] = Field(default_factory=list)


class AnalyzeClustersResponse(BaseModel):
    clusters: list[dict[str, Any]]
    disparity: dict[str, float]
    y_pred: list[int]


class ExplainClustersRequest(BaseModel):
    dataset: StructuredDataset
    cluster_labels: list[int]
    top_n: int = 5


class ExplainClustersResponse(BaseModel):
    explanations: list[dict[str, Any]]


class RegistryRequest(BaseModel):
    B_user: list[str] = Field(default_factory=list)
    B_suggested: list[str] = Field(default_factory=list)
    B_hidden: list[str] = Field(default_factory=list)


class PrioritizeBiasRequest(BaseModel):
    risk_scores: dict[str, float] = Field(default_factory=dict)
    registry_biases: list[str] = Field(default_factory=list)


class PrioritizeBiasResponse(BaseModel):
    prioritized: list[dict[str, Any]]


class GenerateCombinationsRequest(BaseModel):
    dataset: StructuredDataset
    candidate_biases: list[str] = Field(default_factory=list)
    max_depth: int = 2


class GenerateCombinationsResponse(BaseModel):
    combinations: list[dict[str, Any]]


class ClusterMetric(BaseModel):
    cluster: int
    size: int
    accuracy: float
    precision: float
    recall: float


class PipelineResponse(BaseModel):
    B_user: list[str]
    B_suggested: list[str]
    bias_risk_scores: list[dict[str, Any]]
    B_hidden: list[str]
    cluster_labels: list[int]
    cluster_distribution: dict[str, int]
    cluster_disparity: dict[str, float]
    cluster_metrics: list[ClusterMetric]
    cluster_explanations: list[dict[str, Any]]
    bias_registry: BiasRegistry
    prioritized_biases: list[dict[str, Any]]
    bias_combinations: list[dict[str, Any]]


def _sanitize_dataset(dataset: StructuredDataset) -> StructuredDataset:
    # Accept common CSV->JSON artifacts like NaN strings and float NaNs.
    clean_rows: list[dict[str, Any]] = []
    for row in dataset.X:
        clean_row: dict[str, Any] = {}
        for key, value in row.items():
            if isinstance(value, float) and np.isnan(value):
                clean_row[key] = None
            elif isinstance(value, str) and value.strip().lower() == "nan":
                clean_row[key] = None
            else:
                clean_row[key] = value
        clean_rows.append(clean_row)
    return StructuredDataset(
        X=clean_rows,
        Y=dataset.Y,
        B_user=dataset.B_user,
        B_suggested=dataset.B_suggested,
        B_hidden=dataset.B_hidden,
        metadata=dataset.metadata,
    )


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    # Backward-compatible input handling:
    # 1) Wrapped form: {"dataset": {...}, ...}
    # 2) Flat form: {"X": [...], "Y": [...], ...}
    if "dataset" in payload:
        return payload
    if "X" in payload and "Y" in payload:
        dataset = {
            "X": payload.get("X", []),
            "Y": payload.get("Y", []),
            "B_user": payload.get("B_user", []),
            "B_suggested": payload.get("B_suggested", []),
            "B_hidden": payload.get("B_hidden", []),
            "metadata": payload.get("metadata", {}),
        }
        extras = {k: v for k, v in payload.items() if k not in DATASET_KEYS}
        return {"dataset": dataset, **extras}
    return payload


@app.post("/select_bias", response_model=SelectBiasResponse)
def select_bias(payload: dict[str, Any]) -> SelectBiasResponse:
    try:
        parsed = SelectBiasRequest.model_validate(_normalize_payload(payload))
        dataset = _sanitize_dataset(parsed.dataset)
        df = to_dataframe(dataset.X)
        validate_lengths(df, dataset.Y)
        ensure_columns_exist(df, parsed.bias_columns)
        valid_cats = select_categorical_columns(df, parsed.bias_columns)
        if len(valid_cats) != len(parsed.bias_columns):
            invalid = sorted(set(parsed.bias_columns) - set(valid_cats))
            raise ValueError(f"Non-categorical columns cannot be selected as bias columns: {invalid}")

        merged = sorted(set(dataset.B_user + valid_cats))
        return SelectBiasResponse(B_user=merged, validated_columns=valid_cats)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/suggest_bias", response_model=SuggestBiasResponse)
def suggest_bias(payload: dict[str, Any]) -> SuggestBiasResponse:
    try:
        parsed = SuggestBiasRequest.model_validate(_normalize_payload(payload))
        dataset = _sanitize_dataset(parsed.dataset)
        df = to_dataframe(dataset.X)
        validate_lengths(df, dataset.Y)
        if parsed.top_k <= 0:
            raise ValueError("top_k must be > 0.")
        scores = mutual_info_scores(df, dataset.Y)
        ranked = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
        suggested = list(ranked.keys())[: parsed.top_k]
        merged = sorted(set(dataset.B_suggested + suggested))
        return SuggestBiasResponse(B_suggested=merged, ranked_scores=ranked)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/bias_risk", response_model=BiasRiskResponse)
def bias_risk(payload: dict[str, Any]) -> BiasRiskResponse:
    try:
        parsed = BiasRiskRequest.model_validate(_normalize_payload(payload))
        dataset = _sanitize_dataset(parsed.dataset)
        df = to_dataframe(dataset.X)
        validate_lengths(df, dataset.Y)
        y_series = pd.Series(dataset.Y)
        features = parsed.features or df.columns.tolist()
        ensure_columns_exist(df, features)

        risk_rows: list[dict[str, float]] = []
        for feature in features:
            corr = normalized_abs_corr(df[feature], y_series)
            imb = group_imbalance(df[feature])
            gap = missing_gap(df[feature], y_series)
            risk = parsed.weights.w1 * corr + parsed.weights.w2 * imb + parsed.weights.w3 * gap
            risk_rows.append(
                {
                    "feature": feature,
                    "correlation": round(corr, 6),
                    "imbalance": round(imb, 6),
                    "missing_gap": round(gap, 6),
                    "risk": round(float(min(1.0, risk)), 6),
                }
            )
        risk_rows.sort(key=lambda r: r["risk"], reverse=True)
        return BiasRiskResponse(scores=risk_rows)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/discover_hidden_bias", response_model=DiscoverHiddenBiasResponse)
def discover_hidden_bias(payload: dict[str, Any]) -> DiscoverHiddenBiasResponse:
    try:
        parsed = DiscoverHiddenBiasRequest.model_validate(_normalize_payload(payload))
        dataset = _sanitize_dataset(parsed.dataset)
        df = to_dataframe(dataset.X)
        validate_lengths(df, dataset.Y)
        cfg = PipelineConfig(
            clustering_algorithm=parsed.algorithm,
            n_clusters=parsed.n_clusters,
            eps=parsed.eps,
            min_samples=parsed.min_samples,
            top_n_hidden=parsed.top_n_hidden,
        )
        labels, distribution, hidden_candidates = _discover_hidden(df, cfg)
        b_hidden = sorted(set(dataset.B_hidden + hidden_candidates))
        return DiscoverHiddenBiasResponse(
            cluster_labels=labels,
            cluster_distribution=distribution,
            B_hidden=b_hidden,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _discover_hidden(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[list[int], dict[str, int], list[str]]:
    encoded, base_features = encode_mixed_features(df)
    if cfg.clustering_algorithm.lower() == "dbscan":
        model = DBSCAN(eps=cfg.eps, min_samples=cfg.min_samples)
    elif cfg.clustering_algorithm.lower() == "kmeans":
        model = KMeans(n_clusters=cfg.n_clusters, random_state=42, n_init="auto")
    else:
        raise ValueError("clustering_algorithm must be 'kmeans' or 'dbscan'.")

    labels = model.fit_predict(encoded).tolist()
    return labels, {str(k): v for k, v in Counter(labels).items()}, base_features[: cfg.top_n_hidden]


def _cluster_eval(df: pd.DataFrame, y: list[Any], labels: list[int]) -> tuple[list[ClusterMetric], dict[str, float], list[int]]:
    encoded, _ = encode_mixed_features(df)
    y_arr = np.array(y)
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            encoded, y_arr, test_size=0.3, random_state=42, stratify=y_arr
        )
    except ValueError:
        x_train, x_test, y_train, y_test = train_test_split(encoded, y_arr, test_size=0.3, random_state=42)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(encoded).tolist()

    out: list[ClusterMetric] = []
    for cluster_id in sorted(set(labels)):
        idx = [i for i, c in enumerate(labels) if c == cluster_id]
        if not idx:
            continue
        yt = [y[i] for i in idx]
        yp = [y_pred[i] for i in idx]
        out.append(
            ClusterMetric(
                cluster=cluster_id,
                size=len(idx),
                accuracy=round(float(accuracy_score(yt, yp)), 6),
                precision=round(float(precision_score(yt, yp, zero_division=0)), 6),
                recall=round(float(recall_score(yt, yp, zero_division=0)), 6),
            )
        )

    if not out:
        raise ValueError("No valid clusters produced for evaluation.")

    disparity = {
        "accuracy_gap": round(float(max([m.accuracy for m in out]) - min([m.accuracy for m in out])), 6),
        "precision_gap": round(float(max([m.precision for m in out]) - min([m.precision for m in out])), 6),
        "recall_gap": round(float(max([m.recall for m in out]) - min([m.recall for m in out])), 6),
    }
    _ = (x_test, y_test)  # kept to reflect proper split/eval path
    return out, disparity, y_pred


def _cluster_explanations(df: pd.DataFrame, labels: list[int], top_n: int = 5) -> list[dict[str, Any]]:
    work_df = df.copy()
    for col in work_df.columns:
        if not pd.api.types.is_numeric_dtype(work_df[col]):
            work_df[col] = work_df[col].astype("category").cat.codes
        work_df[col] = work_df[col].fillna(-1)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(work_df.values, labels)
    global_importance = dict(
        sorted(
            {f: float(i) for f, i in zip(work_df.columns, rf.feature_importances_)}.items(),
            key=lambda x: x[1],
            reverse=True,
        )
    )

    summaries = []
    for cluster_id in sorted(set(labels)):
        idx = [i for i, c in enumerate(labels) if c == cluster_id]
        cluster_slice = df.iloc[idx]
        representative = {}
        for col in cluster_slice.columns:
            mode = cluster_slice[col].mode(dropna=True)
            representative[col] = str(mode.iloc[0]) if not mode.empty else "N/A"
        top_features = dict(list(global_importance.items())[:top_n])
        summaries.append(
            {
                "cluster": cluster_id,
                "top_features": top_features,
                "summary": (
                    f"Cluster {cluster_id} has {len(idx)} rows; "
                    f"key features {list(top_features.keys())}; "
                    f"representative values {dict(list(representative.items())[:3])}."
                ),
            }
        )
    return summaries


def _intersectional_combinations(
    df: pd.DataFrame, y: list[Any], candidate_biases: list[str], max_depth: int
) -> list[dict[str, Any]]:
    y_series = pd.Series(y)
    output: list[dict[str, Any]] = []
    for depth in range(1, max_depth + 1):
        for combo in combinations(candidate_biases, depth):
            group_key = df[list(combo)].fillna("MISSING").astype(str).agg("|".join, axis=1)
            grouped = pd.DataFrame({"g": group_key, "y": y_series}).groupby("g")["y"].agg(["mean", "count"])
            risk = float(grouped["mean"].max() - grouped["mean"].min()) if len(grouped) > 1 else 0.0
            support = int(grouped["count"].min()) if not grouped.empty else 0
            output.append(
                {
                    "combination": list(combo),
                    "intersectional_risk": round(max(0.0, min(1.0, risk)), 6),
                    "support": support,
                }
            )
    output.sort(key=lambda x: x["intersectional_risk"], reverse=True)
    return output


@app.post("/analyze_clusters", response_model=AnalyzeClustersResponse)
def analyze_clusters(payload: dict[str, Any]) -> AnalyzeClustersResponse:
    try:
        parsed = AnalyzeClustersRequest.model_validate(_normalize_payload(payload))
        dataset = _sanitize_dataset(parsed.dataset)
        df = to_dataframe(dataset.X)
        validate_lengths(df, dataset.Y)
        if len(parsed.cluster_labels) != len(dataset.Y):
            raise ValueError("cluster_labels length must match Y length.")

        if parsed.y_pred:
            if len(parsed.y_pred) != len(dataset.Y):
                raise ValueError("y_pred length must match Y length.")
            y_pred = parsed.y_pred
            y_true = dataset.Y
            metrics: list[ClusterMetric] = []
            for cluster_id in sorted(set(parsed.cluster_labels)):
                idx = [i for i, c in enumerate(parsed.cluster_labels) if c == cluster_id]
                yt = [y_true[i] for i in idx]
                yp = [y_pred[i] for i in idx]
                metrics.append(
                    ClusterMetric(
                        cluster=cluster_id,
                        size=len(idx),
                        accuracy=round(float(accuracy_score(yt, yp)), 6),
                        precision=round(float(precision_score(yt, yp, zero_division=0)), 6),
                        recall=round(float(recall_score(yt, yp, zero_division=0)), 6),
                    )
                )
            disparity = {
                "accuracy_gap": round(float(max([m.accuracy for m in metrics]) - min([m.accuracy for m in metrics])), 6),
                "precision_gap": round(float(max([m.precision for m in metrics]) - min([m.precision for m in metrics])), 6),
                "recall_gap": round(float(max([m.recall for m in metrics]) - min([m.recall for m in metrics])), 6),
            }
        else:
            metrics, disparity, y_pred = _cluster_eval(df, dataset.Y, parsed.cluster_labels)

        return AnalyzeClustersResponse(
            clusters=[m.model_dump() for m in metrics],
            disparity=disparity,
            y_pred=y_pred,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/explain_clusters", response_model=ExplainClustersResponse)
def explain_clusters(payload: dict[str, Any]) -> ExplainClustersResponse:
    try:
        parsed = ExplainClustersRequest.model_validate(_normalize_payload(payload))
        dataset = _sanitize_dataset(parsed.dataset)
        df = to_dataframe(dataset.X)
        validate_lengths(df, dataset.Y)
        if len(parsed.cluster_labels) != len(dataset.Y):
            raise ValueError("cluster_labels length must match Y length.")
        if parsed.top_n <= 0:
            raise ValueError("top_n must be > 0.")
        return ExplainClustersResponse(explanations=_cluster_explanations(df, parsed.cluster_labels, parsed.top_n))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/registry", response_model=BiasRegistry)
def registry(payload: RegistryRequest) -> BiasRegistry:
    merged = sorted(set(payload.B_user + payload.B_suggested + payload.B_hidden))
    return BiasRegistry(
        user_selected=sorted(set(payload.B_user)),
        suggested=sorted(set(payload.B_suggested)),
        hidden=sorted(set(payload.B_hidden)),
        all_biases=merged,
    )


@app.post("/prioritize_bias", response_model=PrioritizeBiasResponse)
def prioritize_bias(payload: PrioritizeBiasRequest) -> PrioritizeBiasResponse:
    if not payload.risk_scores:
        raise HTTPException(status_code=400, detail="risk_scores cannot be empty.")
    scoped_scores = {
        bias: float(payload.risk_scores.get(bias, 0.0))
        for bias in (payload.registry_biases or list(payload.risk_scores.keys()))
    }
    ranked = sorted(scoped_scores.items(), key=lambda x: x[1], reverse=True)
    return PrioritizeBiasResponse(prioritized=[{"feature": f, "risk": r} for f, r in ranked])


@app.post("/generate_combinations", response_model=GenerateCombinationsResponse)
def generate_combinations(payload: dict[str, Any]) -> GenerateCombinationsResponse:
    try:
        parsed = GenerateCombinationsRequest.model_validate(_normalize_payload(payload))
        dataset = _sanitize_dataset(parsed.dataset)
        df = to_dataframe(dataset.X)
        validate_lengths(df, dataset.Y)
        if parsed.max_depth < 1 or parsed.max_depth > 2:
            raise ValueError("max_depth must be in [1, 2].")
        if not parsed.candidate_biases:
            raise ValueError("candidate_biases cannot be empty.")
        ensure_columns_exist(df, parsed.candidate_biases)
        return GenerateCombinationsResponse(
            combinations=_intersectional_combinations(df, dataset.Y, parsed.candidate_biases, parsed.max_depth)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _execute_pipeline(payload: PipelineRequest) -> PipelineResponse:
    try:
        dataset = _sanitize_dataset(payload.dataset)
        df = to_dataframe(dataset.X)
        validate_lengths(df, dataset.Y)
        y = dataset.Y
        cfg = payload.config

        if cfg.combination_depth < 1 or cfg.combination_depth > 2:
            raise ValueError("combination_depth must be in [1, 2].")

        # 1) User Bias Selection
        if payload.user_bias_columns:
            ensure_columns_exist(df, payload.user_bias_columns)
            valid_user_bias = select_categorical_columns(df, payload.user_bias_columns)
            if len(valid_user_bias) != len(payload.user_bias_columns):
                invalid = sorted(set(payload.user_bias_columns) - set(valid_user_bias))
                raise ValueError(f"Non-categorical user bias columns: {invalid}")
        else:
            valid_user_bias = []
        b_user = sorted(set(dataset.B_user + valid_user_bias))

        # 2) Bias Candidate Generator
        if cfg.top_k_suggested <= 0:
            raise ValueError("top_k_suggested must be > 0.")
        mi = mutual_info_scores(df, y)
        ranked_mi = dict(sorted(mi.items(), key=lambda kv: kv[1], reverse=True))
        suggested = list(ranked_mi.keys())[: cfg.top_k_suggested]
        b_suggested = sorted(set(dataset.B_suggested + suggested))

        # 3) Bias Risk Scoring
        y_series = pd.Series(y)
        risk_rows: list[dict[str, float]] = []
        for feature in df.columns:
            corr = normalized_abs_corr(df[feature], y_series)
            imb = group_imbalance(df[feature])
            gap = missing_gap(df[feature], y_series)
            risk = (
                cfg.risk_weights.w1 * corr + cfg.risk_weights.w2 * imb + cfg.risk_weights.w3 * gap
            )
            risk_rows.append(
                {
                    "feature": feature,
                    "correlation": round(corr, 6),
                    "imbalance": round(imb, 6),
                    "missing_gap": round(gap, 6),
                    "risk": round(float(min(1.0, risk)), 6),
                }
            )
        risk_rows.sort(key=lambda r: r["risk"], reverse=True)

        # 4) Hidden Bias Discovery
        labels, distribution, hidden_candidates = _discover_hidden(df, cfg)
        b_hidden = sorted(set(dataset.B_hidden + hidden_candidates))

        # 5) Cluster Bias Analyzer
        cluster_metrics, cluster_disparity, _ = _cluster_eval(df, y, labels)

        # 6) Hidden Bias Attribution
        explanations = _cluster_explanations(df, labels)

        # 7) Bias Registry
        all_biases = sorted(set(b_user + b_suggested + b_hidden))
        registry = BiasRegistry(
            user_selected=b_user,
            suggested=b_suggested,
            hidden=b_hidden,
            all_biases=all_biases,
        )

        # 8) Bias Prioritization
        risk_map = {r["feature"]: r["risk"] for r in risk_rows}
        prioritized = [{"feature": b, "risk": float(risk_map.get(b, 0.0))} for b in all_biases]
        prioritized.sort(key=lambda x: x["risk"], reverse=True)

        # 9) Bias Combination
        combinations_out = _intersectional_combinations(df, y, all_biases, cfg.combination_depth)

        return PipelineResponse(
            B_user=b_user,
            B_suggested=b_suggested,
            bias_risk_scores=risk_rows,
            B_hidden=b_hidden,
            cluster_labels=labels,
            cluster_distribution=distribution,
            cluster_disparity=cluster_disparity,
            cluster_metrics=cluster_metrics,
            cluster_explanations=explanations,
            bias_registry=registry,
            prioritized_biases=prioritized,
            bias_combinations=combinations_out,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/orchestrate_pipeline", response_model=PipelineResponse)
def orchestrate_pipeline(payload: dict[str, Any]) -> PipelineResponse:
    parsed = PipelineRequest.model_validate(_normalize_payload(payload))
    return _execute_pipeline(parsed)


@app.post("/run_pipeline", response_model=PipelineResponse)
def run_pipeline(payload: dict[str, Any]) -> PipelineResponse:
    parsed = PipelineRequest.model_validate(_normalize_payload(payload))
    return _execute_pipeline(parsed)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "monolith"}
