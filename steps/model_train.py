import logging
import pandas as pd
from zenml import step
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor
from steps.config import ModelConfig
import mlflow

from zenml.client import Client

experiment_tracker = Client().active_stack.experiment_tracker


@step(experiment_tracker=experiment_tracker)
def train(df: pd.DataFrame) -> RegressorMixin:
    """
    Docstring for train

    :param df: Description
    :type df: pd.DataFrame
    :return: Description
    :rtype: RegressorMixin
    """
    try:
        X_train = df["x"].to_frame()
        y_train = df["y"]

        config = ModelConfig()
        if config.model_name == "LinearRegression":
            mlflow.sklearn.autolog()
            model = LinearRegression()
            logging.info(f"Instantiated model: {config.model_name}")
        elif config.model_name == "Ridge":
            mlflow.sklearn.autolog()
            model = Ridge()
            logging.info(f"Instantiated model: {config.model_name}")
        elif config.model_name == "SGDRegressor":
            mlflow.sklearn.autolog()
            model = SGDRegressor()
            logging.info(f"Instantiated model: {config.model_name}")
        model.fit(X=X_train, y=y_train)
        logging.info("training complete")
        return model
    except Exception as e:
        logging.error(e)
        raise e
