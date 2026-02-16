from pydantic import BaseModel

class ModelConfig(BaseModel):
    model_name: str = "LinearRegression"