import logging
import pandas as pd
from zenml import step


@step
def ingest_data(split: str = "train") -> pd.DataFrame:
    """
    Ingests data

    Args:
        split: "train" or "test"
    Returns:
        df: pd.DataFrame
    """
    try:
        if split.strip() == "train":
            path = "data/archive/train.csv"
        elif split.strip() == "test":
            path = "data/archive/test.csv"
        else:
            raise ValueError("value of split should be either train or test")

        df = pd.read_csv(path)
        logging.info("Ingested data...")
        return df
    except Exception as e:
        logging.error(e)
        raise e
