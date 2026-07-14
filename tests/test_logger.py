import os
import sys
import logging
import tempfile
import pytest

sys.path.insert(0, r"D:\Best_TV\PicSeek")

from utils.logger import get_logger, configure_logging, _clear_handlers


def _reset_logging():
    root = logging.getLogger()
    _clear_handlers(root)
    root.setLevel(logging.WARNING)


class TestLogger:
    def teardown_method(self):
        _reset_logging()

    def test_get_logger_returns_logger(self):
        log = get_logger("test_module")
        assert log is not None
        assert log.name == "test_module"

    def test_log_writes_to_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            configure_logging(
                log_dir=tmpdir,
                log_file="test.log",
                console_stream=open(os.devnull, "w"),
            )
            log = get_logger("file_test")
            log.info("hello from test")
            log.error("error message")

            for handler in log.root.handlers:
                handler.flush()
                handler.close()
            _reset_logging()

            log_path = os.path.join(tmpdir, "test.log")
            assert os.path.exists(log_path)
            with open(log_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "hello from test" in content
            assert "error message" in content

    def test_log_level_filtering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            configure_logging(
                log_dir=tmpdir,
                log_file="level.log",
                log_level=30,
                console_stream=open(os.devnull, "w"),
            )
            log = get_logger("level_test")
            log.debug("should not appear")
            log.warning("should appear")

            for handler in log.root.handlers:
                handler.flush()
                handler.close()
            _reset_logging()

            log_path = os.path.join(tmpdir, "level.log")
            with open(log_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "should not appear" not in content
            assert "should appear" in content

    def test_default_log_dir_is_project_logs(self):
        from utils.logger import _get_default_log_dir
        log_dir = _get_default_log_dir()
        assert log_dir.endswith(os.path.join("PicSeek", "logs"))