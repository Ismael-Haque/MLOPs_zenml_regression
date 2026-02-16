from zenml import pipeline
from steps.ingest_data import ingest_data
from steps.preproces_data import preprocess
from steps.model_train import train
from steps.evaluate_model import evaluate
from steps.config import ModelConfig


@pipeline(enable_cache=True)
def train_pipeline():
    df = ingest_data()
    df = preprocess(df)
    model = train(df)
    mse = evaluate(model)
