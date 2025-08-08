from pydantic import BaseModel
from typing import List, Optional

class FeatureRow(BaseModel):
    player_id: str
    player_name: str
    season: int
    week: int
    position: str
    team: str
    fantasy_points: float
    lag1_fp: float
    roll3_fp: float
    usage_share: float
    team_pass_play_pct: float

class PredictRequest(BaseModel):
    season: int
    week: int
    position: Optional[str] = None
    team: Optional[str] = None
    player_ids: Optional[List[str]] = None

class PredictResponse(BaseModel):
    predictions: List[dict]
