"""
Nginx 生命周期管理
在 Windows 下启动 / 停止 / 检测 Nginx 静态图片服务器。
"""

import logging
import os
import subprocess
import time
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_NGINX_PORT = 8089


class NginxManager:
    """管理本地 Nginx 实例。

    用法:
        ngx = NginxManager()
        ngx.start()
        # ... 使用 http://localhost:8089/pic/xxx.jpg ...
        ngx.stop()
    """

    def __init__(
        self,
        nginx_dir: Optional[str] = None,
        port: int = DEFAULT_NGINX_PORT,
    ):
        from config import PROJECT_ROOT

        self._project_root = PROJECT_ROOT
        self._nginx_dir = nginx_dir or os.path.join(PROJECT_ROOT, "nginx")
        self._nginx_exe = os.path.join(self._nginx_dir, "nginx.exe")
        self._port = port
        self._pid: int = 0

    @property
    def is_available(self) -> bool:
        """检查 nginx.exe 是否存在。"""
        return os.path.isfile(self._nginx_exe)

    @property
    def is_running(self) -> bool:
        """检查 Nginx 是否正在运行。"""
        if self._pid and self._process_alive(self._pid):
            return True
        return self._check_port()

    def _check_port(self) -> bool:
        """检查 Nginx 端口是否被占用。"""
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(1)
            result = sock.connect_ex(("127.0.0.1", self._port))
            return result == 0
        finally:
            sock.close()

    @staticmethod
    def _process_alive(pid: int) -> bool:
        try:
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}"],
                capture_output=True, text=True,
            )
            return "nginx.exe" in result.stdout
        except Exception:
            return False

    def start(self) -> bool:
        """启动 Nginx。成功返回 True。"""
        if not self.is_available:
            logger.warning("nginx.exe 未找到，跳过 Nginx 启动。请将 nginx.exe 放到 nginx/ 目录")
            return False

        if self.is_running:
            logger.info("Nginx 已在运行 (端口 %d)", self._port)
            return True

        # 确保运行时目录存在
        os.makedirs(os.path.join(self._nginx_dir, "logs"), exist_ok=True)
        os.makedirs(os.path.join(self._nginx_dir, "temp"), exist_ok=True)

        logger.info("正在启动 Nginx (端口 %d)...", self._port)
        try:
            proc = subprocess.Popen(
                [self._nginx_exe, "-c", os.path.join(self._nginx_dir, "conf", "nginx.conf")],
                cwd=self._nginx_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            time.sleep(1)

            if self._check_port():
                self._pid = proc.pid
                logger.info("Nginx 启动成功 (PID: %d, 端口: %d)", self._pid, self._port)
                return True
            else:
                logger.warning("Nginx 启动后端口未响应，可能配置有误")
                return False
        except Exception:
            logger.warning("Nginx 启动失败", exc_info=True)
            return False

    def stop(self) -> None:
        """停止 Nginx。"""
        if not self.is_running:
            return

        logger.info("正在停止 Nginx...")
        try:
            subprocess.run(
                [self._nginx_exe, "-c", os.path.join(self._nginx_dir, "conf", "nginx.conf"),
                 "-s", "quit"],
                cwd=self._nginx_dir,
                capture_output=True, timeout=5,
            )
            logger.info("Nginx 已停止 (graceful)")
        except Exception:
            logger.warning("Nginx 优雅停止失败，强制终止...")
            subprocess.run(
                ["taskkill", "/F", "/IM", "nginx.exe"],
                capture_output=True,
            )
        self._pid = 0

    def install_guide(self) -> str:
        """返回 Nginx 安装指引。"""
        return f"""
===== Nginx 安装指引 =====

1. 下载 Windows 版 Nginx:
   http://nginx.org/en/download.html
   推荐版本: nginx-1.26.x (stable)

2. 解压后，将以下文件复制到项目目录:
   - nginx.exe          -> {self._nginx_dir}\\nginx.exe
   - conf\\mime.types    -> {self._nginx_dir}\\conf\\mime.types
   提示: 只需这两个文件即可运行

3. 重新启动 PicSeek:
   python app.py
"""