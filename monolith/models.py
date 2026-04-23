from typing import Any, Dict, List

from pydantic import BaseModel, Field


class StructuredDataset(BaseModel):
    X: List[Dict[str, Any]]
    Y: List[Any]
    B_user: List[str] = Field(default_factory=list)
    B_suggested: List[str] = Field(default_factory=list)
    B_hidden: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RiskWeights(BaseModel):
    w1: float = 0.4
    w2: float = 0.4
    w3: float = 0.2


class BiasRegistry(BaseModel):
    user_selected: List[str] = Field(default_factory=list)
    suggested: List[str] = Field(default_factory=list)
    hidden: List[str] = Field(default_factory=list)
    all_biases: List[str] = Field(default_factory=list)
