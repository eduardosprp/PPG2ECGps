import tomllib  # Python ≥3.11
import tomli_w
import logging
import logging.config
from pathlib import Path

config_dict = {
    "version": 1,
    "disable_existing_loggers": True,
    "formatters": {
        "simple": {
            "format": "[%(levelname)s] %(message)s"
        },
        "detailed": {
            "format": "[%(asctime)s] [%(levelname)s] %(message)s",
            "datefmt": "%Y-%m-%dT%H:%M:%S%z"
        }
    },
    "handlers": {
        "stdout": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "simple",
            "stream": "ext://sys.stderr"
        },    
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "DEBUG",
            "formatter": "detailed",
            "filename": "test.log",
            "maxBytes": 10_000_000,
            "backupCount": 3
        }
    },
    "loggers": {
        "file_and_stdout": {
            "level": "INFO",
            "handlers": ["stdout", "file"],
        },
        "file_only": {
            "level": "INFO",
            "handlers": ["file"],
        },
        "stdout_only": {
            "level": "INFO",
            "handlers": ["stdout"],
        },
        "debug": {
            "level": "DEBUG",
            "handlers": ["stdout"],
        },
    }
}

def save_dict_to_toml(data, filepath):
    with open(filepath, "wb") as f:
        tomli_w.dump(data, f)

def load_toml_to_dict(filepath):
    with open(filepath, "rb") as f:
        return tomllib.load(f)


def load_logging_config(config_path, log_path="log.log"):
    config_dict = load_toml_to_dict(config_path)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    config_dict["handlers"]["file"]["filename"] = log_path
    return config_dict

def setup_logger(
    config_path,
    log_path="log.log",
    logger_name="stdout_only",
    log_level=None,
):
    loaded_config = load_logging_config(config_path, log_path)
    if log_level is not None:
        loaded_config["loggers"][logger_name]["level"] = log_level
    loaded_config["loggers"]["root"] = loaded_config["loggers"][logger_name].copy()
    logging.config.dictConfig(loaded_config)
    logger = logging.getLogger("root")
    return logger

if __name__ == "__main__":

    save_dict_to_toml(config_dict, "logging_config.toml")
    
    logger = setup_logger(
        "logging_config.toml", "test2.log", "file_and_stdout", "DEBUG"
    )
    logger.debug("debug message")
    logger.info("info message")
    logger.warning("warning message")
    logger.error("error message")
    logger.critical("critical message")
    
    try:
        1 / 0
    except ZeroDivisionError:
        logger.exception("exception message")