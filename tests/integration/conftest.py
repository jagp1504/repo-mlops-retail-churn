import pytest

from retail_churn.config import load_config
from retail_churn.spark_session import create_spark


@pytest.fixture(scope="session")
def spark():
    session = create_spark(load_config())
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()
