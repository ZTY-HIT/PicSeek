"""
通用日志配置模块
支持多级别日志记录、日志轮转和分离控制台/文件输出
"""

import logging
from logging.handlers import RotatingFileHandler
import os
import sys
from typing import Optional

# 默认配置参数
def _get_default_log_dir():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs"
    )

DEFAULT_LOG_DIR = _get_default_log_dir()
DEFAULT_LOG_FILE = "picseek.log"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_BACKUP_COUNT = 5
DEFAULT_LOG_LEVEL = logging.INFO
DEFAULT_CONSOLE_LEVEL = logging.INFO
DEFAULT_LOG_FORMAT = "%(asctime)s.%(msecs)03d - %(threadName)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_CONSOLE_STREAM = sys.stdout

_log_configured = False


def configure_logging(
        log_dir: Optional[str] = None,
        log_file: Optional[str] = None,
        max_bytes: Optional[int] = None,
        backup_count: Optional[int] = None,
        log_level: Optional[int] = None,
        console_level: Optional[int] = None,
        console_stream=None,
        log_format: Optional[str] = None,
        date_format: Optional[str] = None
):
    global _log_configured

    log_dir = log_dir or DEFAULT_LOG_DIR
    log_file = log_file or DEFAULT_LOG_FILE
    max_bytes = max_bytes or DEFAULT_MAX_BYTES
    backup_count = backup_count or DEFAULT_BACKUP_COUNT
    log_level = log_level or DEFAULT_LOG_LEVEL
    console_level = console_level or DEFAULT_CONSOLE_LEVEL
    console_stream = console_stream or DEFAULT_CONSOLE_STREAM
    log_format = log_format or DEFAULT_LOG_FORMAT
    date_format = date_format or DEFAULT_DATE_FORMAT

    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    _clear_handlers(root_logger)

    formatter = logging.Formatter(log_format, date_format)

    file_handler = RotatingFileHandler(
        filename=log_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8"
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(console_stream)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    _log_configured = True


def _clear_handlers(logger: logging.Logger):
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()


def get_logger(name: Optional[str] = None) -> logging.Logger:
    if not _log_configured:
        configure_logging()
    _logger = logging.getLogger(name)
    _logger.setLevel(DEFAULT_LOG_LEVEL)
    return _logger


configure_logging()