"""app.py 模块测试（CLI 参数解析 + --help 输出）。"""

import os
import sys

sys.path.insert(0, r"D:\Best_TV\PicSeek")


class TestAppCLI:
    """验证 CLI 参数解析。"""

    def test_help_output(self, capsys):
        from app import parse_args
        import sys as _sys
        _sys.argv = ["app.py", "--help"]
        try:
            parse_args()
        except SystemExit:
            pass
        captured = capsys.readouterr()
        assert "--port" in captured.out
        assert "--reset-db" in captured.out
        assert "--share" in captured.out

    def test_default_args(self):
        import sys as _sys
        _sys.argv = ["app.py"]
        from app import parse_args
        args = parse_args()
        assert args.port == 7860
        assert args.reset_db is False
        assert args.share is False

    def test_custom_port(self):
        import sys as _sys
        _sys.argv = ["app.py", "--port", "9999"]
        from app import parse_args
        args = parse_args()
        assert args.port == 9999

    def test_reset_db_flag(self):
        import sys as _sys
        _sys.argv = ["app.py", "--reset-db"]
        from app import parse_args
        args = parse_args()
        assert args.reset_db is True

    def test_share_flag(self):
        import sys as _sys
        _sys.argv = ["app.py", "--share"]
        from app import parse_args
        args = parse_args()
        assert args.share is True