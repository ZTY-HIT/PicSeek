"""
PicSeek 主入口
启动 Gradio Web 服务，提供文搜图 / 图搜图功能。
"""

import argparse
import atexit
from typing import Any
import logging
import os
import signal
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LOG_FILE, MILVUS_DB_FILE, MILVUS_DATA_DIR
from utils.logger import configure_logging

logger = logging.getLogger(__name__)

_db: Any = None
_demo: Any = None
_nginx: Any = None
_shutting_down: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PicSeek - 本地跨模态图文检索系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python app.py                      # 启动服务 (默认端口 7860)
  python app.py --port 8888          # 指定端口
  python app.py --reset-db           # 重建向量数据库
  python app.py --no-nginx           # 不启动 Nginx（仅 Gradio 直接读文件）
        """,
    )
    parser.add_argument("--port", type=int, default=7860, help="Web 服务端口 (默认: 7860)")
    parser.add_argument("--reset-db", action="store_true", help="删除并重建向量数据库")
    parser.add_argument("--share", action="store_true", help="通过 Gradio 生成公网临时链接")
    parser.add_argument("--no-nginx", action="store_true", help="禁用 Nginx 静态文件托管")
    parser.add_argument("--nginx-port", type=int, default=8089, help="Nginx 端口 (默认: 8089)")
    parser.add_argument("--install-nginx-guide", action="store_true", help="显示 Nginx 安装指引")
    return parser.parse_args()


def _check_port(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(1)
        result = sock.connect_ex(("127.0.0.1", port))
        return result == 0
    finally:
        sock.close()


def _cleanup_milvus_lite() -> None:
    import subprocess
    try:
        result = subprocess.run(
            ["taskkill", "/F", "/IM", "milvus_lite.exe"],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            logger.info("已清理残留的 milvus_lite 进程")
    except Exception:
        pass


def _shutdown() -> None:
    global _shutting_down
    if _shutting_down:
        return
    _shutting_down = True
    logger.info("正在关闭 PicSeek...")

    if _nginx is not None:
        try:
            _nginx.stop()
        except Exception:
            pass

    if _db is not None:
        try:
            _db.close()
            logger.info("Milvus Lite 已关闭")
        except Exception:
            pass

    time.sleep(0.5)
    _cleanup_milvus_lite()
    logger.info("PicSeek 已关闭")


def _signal_handler(signum, frame):
    logger.info("收到信号 %s，正在退出...", signum)
    _shutdown()
    sys.exit(0)


def main() -> None:
    global _db, _demo, _nginx

    args = parse_args()

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    configure_logging(log_dir=log_dir, log_file=LOG_FILE)
    logger.info("PicSeek 启动中...")

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    atexit.register(_shutdown)

    # --install-nginx-guide
    if args.install_nginx_guide:
        from nginx_manager import NginxManager
        print(NginxManager(port=args.nginx_port).install_guide())
        return

    # 检查 Gradio 端口
    if _check_port(args.port):
        print(f"⚠ 端口 {args.port} 已被占用，尝试清理残留进程...")
        _cleanup_milvus_lite()
        time.sleep(2)
        if _check_port(args.port):
            print(f"❌ 端口 {args.port} 仍被占用，请手动关闭占用进程后重试")
            sys.exit(1)

    os.makedirs(MILVUS_DATA_DIR, exist_ok=True)

    # 加载模型
    logger.info("加载 M2-Encoder 模型 (CPU)...")
    try:
        from embedding.m2_embedding import M2Embedding
        embedder = M2Embedding()
    except Exception:
        logger.critical("模型加载失败", exc_info=True)
        print("❌ 模型加载失败，请检查环境配置")
        sys.exit(1)

    # 连接数据库
    logger.info("连接 Milvus Lite: %s", MILVUS_DB_FILE)
    from database.milvus_client import MilvusClientWrapper
    _db = MilvusClientWrapper()

    if args.reset_db:
        logger.warning("--reset-db: 删除旧数据库")
        _db.drop_collection()

    _db.create_collection()
    _db.create_index()

    # Nginx
    nginx_url = None
    if not args.no_nginx:
        from nginx_manager import NginxManager
        _nginx = NginxManager(port=args.nginx_port)
        if _nginx.is_available:
            if _nginx.start():
                nginx_url = f"http://localhost:{args.nginx_port}/pic/"
        else:
            logger.info("Nginx 未安装，跳过（使用 --install-nginx-guide 查看安装指引）")

    # 构建界面
    logger.info("构建 Gradio 界面...")
    from webui.search_ui import build_ui
    _demo = build_ui(embedder, _db, nginx_url=nginx_url)

    # 启动
    logger.info("启动 Web 服务 (端口: %d)...", args.port)
    print(f"\n{'='*50}")
    print("  PicSeek 已启动!")
    print(f"  Gradio : http://localhost:{args.port}")
    if nginx_url:
        print(f"  Nginx  : {nginx_url}")
    print("  图库目录: pics/")
    print(f"  数据库  : {MILVUS_DB_FILE}")
    print("  按 Ctrl+C 优雅退出")
    print(f"{'='*50}\n")

    try:
        _demo.launch(
            server_name="0.0.0.0",
            server_port=args.port,
            share=args.share,
            inbrowser=False,
        )
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown()


if __name__ == "__main__":
    main()