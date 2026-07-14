"""
PicSeek 主入口
启动 Gradio Web 服务，提供文搜图 / 图搜图功能。
"""

import argparse
import logging
import os
import sys

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LOG_FILE, MILVUS_DB_FILE, MILVUS_DATA_DIR
from utils.logger import configure_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PicSeek - 本地跨模态图文检索系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python app.py                    # 启动服务 (默认端口 7860)
  python app.py --port 8888       # 指定端口
  python app.py --reset-db        # 重建向量数据库
        """,
    )
    parser.add_argument(
        "--port", type=int, default=7860, help="Web 服务端口 (默认: 7860)"
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="删除并重建向量数据库",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="通过 Gradio 生成公网临时链接",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 初始化日志
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    configure_logging(log_dir=log_dir, log_file=LOG_FILE)
    logger.info("PicSeek 启动中...")

    # 确保数据目录存在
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
    db = MilvusClientWrapper()

    if args.reset_db:
        logger.warning("--reset-db: 删除旧数据库")
        db.drop_collection()

    db.create_collection()
    db.create_index()

    # 构建界面
    logger.info("构建 Gradio 界面...")
    from webui.search_ui import build_ui
    demo = build_ui(embedder, db)

    # 启动
    logger.info("启动 Web 服务 (端口: %d)...", args.port)
    print(f"\n{'='*50}")
    print("  PicSeek 已启动!")
    print(f"  本地地址: http://localhost:{args.port}")
    print("  图库目录: pics/")
    print(f"  数据库: {MILVUS_DB_FILE}")
    print(f"{'='*50}\n")

    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        inbrowser=False,
    )


if __name__ == "__main__":
    main()