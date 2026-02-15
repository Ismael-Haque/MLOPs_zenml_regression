import logging
import pandas as pd
from zenml import step
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression


@step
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
        model = LinearRegression()
        model.fit(X=X_train, y=y_train)
        logging.info("training complete")
        return model
    except Exception as e:
        logging.error(e)
        raise e
