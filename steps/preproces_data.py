import logging
import pandas as pd
from zenml import step


@step
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preproceses the data.
    - Drops the rows with NaN values

    :param df: Description
    :type df: pd.DataFrame
    :return: Description
    :rtype: pd.DataFrame
    """
    try:
        df = df.dropna()
        logging.info("Dropped rows with NaN values")
        return df
    except Exception as e:
        logging.error(e)
        raise e
