# Virtual Environment
- create virtual environment : `uv venv --python 3.12`
- activate virtual environment : `source .venv/bin/activate`
- initialize the project as an app: `uv init --app`. This command initializes git, creates *.gitignore*, *.python-version*, *pyproject.toml* & *main.py* files.

# Create a folder named *data*
- Download data from this link: https://www.kaggle.com/datasets/andonians/random-linear-regression
- Extract the zip file and then paste the folder with extracted data inside **data** folder

# Create a folder named *notebooks*
- create a file named *eda.ipynb* for Exploratory data analysis

# Install scikit-learn
- install scikit-learn within virtual environment `uv add scikit-learn`

# Install matplotlib
- install matplotlib within virtual environment `uv add matplotlib`

# Install zenml[server]
- install zenml[server] within virtual environment `uv add "zenml[server]"`

# Open the zenml dashboard in your browser
- `zenml login --local`

# Modularize the directory
- create `__init__.py` file.

# Create a directory named *steps*
- create `__init__.py` file inside the directory
- create *ingest_data.py* file and write code for ingesting data
```python
import logging
import pandas as pd
from zenml import step


@step
def ingest_data() -> pd.DataFrame:
    """
    Ingests data

    Args:
        None
    Returns:
        df: pd.DataFrame
    """
    try:
        df = pd.read_csv("../data/archive/train.csv")
        logging.info("Ingested data...")
        return df
    except Exception as e:
        logging.error(e)
        raise e

```

# Preprocess Data
- create a *preprocess_data.py* file and place the code from bellow:

```python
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
```

# Train Model
- create a *model_train.py* file and place the code from bellow:
```python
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

```

# evaluate model
- create a *evaluate_model.py* file and place the code from bellow:
```python
import logging
import pandas as pd
from zenml import step
from sklearn.base import RegressorMixin
from sklearn.metrics import mean_squared_error

from steps.ingest_data import ingest_data
from steps.preproces_data import preprocess


@step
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
        logging.info(f"mse for test data: {mse}")
        return mse
    except Exception as e:
        logging.error(e)
        raise e
```

# Create *training_pipeline.py* inside *pipelines* directory
```python
from zenml import pipeline
from steps.ingest_data import ingest_data
from steps.preproces_data import preprocess
from steps.model_train import train
from steps.evaluate_model import evaluate


@pipeline
def train_pipeline():
    df = ingest_data()
    df = preprocess(df)
    model = train(df)
    mse = evaluate(model)
```

# Create a *run_pipeline.py* file inside the root project directory
```python
from pipelines.training_pipeline import train_pipeline

if __name__ == "__main__":
    train_pipeline()
```

# Install `pip` then run the following commands to run the whole pipeline
- first launch the dashboard locally `zenml login --local`
- run `python run_pipeline.py` to run the whole training pipeline

# Create a *config.py* file inside *steps* directory
```python
from pydantic import BaseModel

class ModelConfig(BaseModel):
    model_name: str = "LinearRegression"
```
### changes in *training_pipeline.py*
```python
from zenml import pipeline
from steps.ingest_data import ingest_data
from steps.preproces_data import preprocess
from steps.model_train import train
from steps.evaluate_model import evaluate


@pipeline(enable_cache=True) # newly added to enable caching
def train_pipeline():
    df = ingest_data()
    df = preprocess(df)
    model = train(df)
    mse = evaluate(model)
```

### changes in *model_train.py*
```python
import logging
import pandas as pd
from zenml import step
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor
from steps.config import ModelConfig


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

        config = ModelConfig()
        if config.model_name == "LinearRegression":
            model = LinearRegression()
            logging.info(f"Instantiated model: {config.model_name}")
        elif config.model_name == "Ridge":
            model = Ridge()
            logging.info(f"Instantiated model: {config.model_name}")
        elif config.model_name == "SGDRegressor":
            model = SGDRegressor()
            logging.info(f"Instantiated model: {config.model_name}")
        model.fit(X=X_train, y=y_train)
        logging.info("training complete")
        return model
    except Exception as e:
        logging.error(e)
        raise e

```
