import logging
import pandas as pd
from zenml import step
from sklearn.base import RegressorMixin
from sklearn.metrics import mean_squared_error

from steps.ingest_data import ingest_data
from steps.preproces_data import preprocess

from zenml.client import Client
import mlflow

experiment_tracker = Client().active_stack.experiment_tracker


@step(experiment_tracker=experiment_tracker)
def evaluate(model: RegressorMixin) -> float:
    """
    Docstring for evaluate

    :param model: Description
    :type model: RegressorMixin
    :param test_df: Description
    :return: Description
    :rtype: float
    """
    try:
        test_df = ingest_data(split="test")
        test_df = preprocess(test_df)
        y = test_df["y"]
        df = test_df["x"].to_frame()

        y_pred = model.predict(df)
        logging.info("prediction for evaluation completed")
        mse = mean_squared_error(y, y_pred)
        mlflow.log_metric("mse", mse)
        logging.info(f"mse for test data: {mse}")
        return mse
    except Exception as e:
        logging.error(e)
        raise e
