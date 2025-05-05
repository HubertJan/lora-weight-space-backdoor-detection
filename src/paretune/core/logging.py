import logging

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"

logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
)


def setup_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
