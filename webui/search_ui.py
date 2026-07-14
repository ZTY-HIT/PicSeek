"""
Gradio Web 搜索界面
文搜图 + 图搜图 + 素材管理，三个 Tab。
"""

import logging
import os
from typing import Any, List, Optional, Tuple

import gradio as gr

from config import DEFAULT_TOP_K, IMAGE_DIR

logger = logging.getLogger(__name__)

TOP_K_CHOICES = [1, 2, 5, 10]


def build_ui(
    embedding_model: Any,
    milvus_client: Any,
    nginx_url: Optional[str] = None,
) -> gr.Blocks:
    """构建 Gradio 界面。

    Args:
        embedding_model: M2Embedding 实例。
        milvus_client: MilvusClientWrapper 实例。
        nginx_url: Nginx 图片托管地址 (如 http://localhost:8089/pic/)，None 则用本地路径。

    Returns:
        gr.Blocks 对象，调用 .launch() 启动。
    """
    from pipeline.indexer import ImageIndexer

    indexer = ImageIndexer(embedding_model, milvus_client)

    # ---- 文搜图 ----
    def search_by_text(query: str, top_k: int) -> List[Tuple[str, str]]:
        if not query or not query.strip():
            return []
        try:
            vec = embedding_model.encode_text(query.strip())
            results = milvus_client.search(vec, top_k=int(top_k))
            return _format_gallery(results, nginx_url)
        except Exception:
            logger.exception("文搜图失败")
            return []

    # ---- 图搜图 ----
    def search_by_image(image: Optional[Any], top_k: int) -> List[Tuple[str, str]]:
        if image is None:
            return []
        try:
            vec = embedding_model.encode_image(image)
            results = milvus_client.search(vec, top_k=int(top_k))
            return _format_gallery(results, nginx_url)
        except Exception:
            logger.exception("图搜图失败")
            return []

    # ---- 素材管理 ----
    def get_library_stats() -> str:
        try:
            count = milvus_client.get_count()
            lines = [f"### 当前图库: **{count}** 张图片"]
            lines.append(f"\n素材目录: `{IMAGE_DIR}`")
            if nginx_url:
                lines.append(f"\nNginx 托管: {nginx_url}")
            return "\n".join(lines)
        except Exception:
            return "### 图库统计: 获取失败"

    def do_index_images(progress=gr.Progress()) -> str:
        try:
            result = indexer.index_all(
                progress_callback=lambda done, total: progress(float(done) / total, f"入库中... {done}/{total}")
            )
            return f"✅ 入库完成！新增 **{result['new']}** 张，跳过 **{result['skipped']}** 张，错误 **{result['errors']}** 张"
        except Exception:
            logger.exception("入库失败")
            return "❌ 入库失败，请查看日志"

    # ---- 构建界面 ----
    with gr.Blocks(title="PicSeek - 本地图文检索") as demo:
        gr.Markdown("# PicSeek 本地图文检索")

        with gr.Tabs():
            # Tab 1: 文搜图
            with gr.TabItem("文搜图"):
                with gr.Row():
                    text_input = gr.Textbox(
                        label="输入文字描述",
                        placeholder="例如: 海边日落、赛博朋克城市、可爱猫咪...",
                        scale=4,
                    )
                    text_topk = gr.Dropdown(
                        choices=TOP_K_CHOICES, value=DEFAULT_TOP_K, label="Top-K", scale=1
                    )
                    text_btn = gr.Button("检索", variant="primary", scale=1)
                text_gallery = gr.Gallery(label="检索结果", columns=4, height="auto")
                text_input.submit(search_by_text, [text_input, text_topk], text_gallery)
                text_btn.click(search_by_text, [text_input, text_topk], text_gallery)

            # Tab 2: 图搜图
            with gr.TabItem("图搜图"):
                with gr.Row():
                    img_input = gr.Image(type="pil", label="上传参考图片", scale=3)
                    with gr.Column(scale=1):
                        img_topk = gr.Dropdown(
                            choices=TOP_K_CHOICES, value=DEFAULT_TOP_K, label="Top-K"
                        )
                        img_btn = gr.Button("检索", variant="primary")
                img_gallery = gr.Gallery(label="检索结果", columns=4, height="auto")
                img_btn.click(search_by_image, [img_input, img_topk], img_gallery)
                img_input.change(search_by_image, [img_input, img_topk], img_gallery)

            # Tab 3: 素材管理
            with gr.TabItem("素材管理"):
                stats_md = gr.Markdown(get_library_stats, every=5)
                index_btn = gr.Button("🔄 扫描新图片并入库", variant="primary")
                index_result = gr.Markdown("")
                index_btn.click(
                    do_index_images, inputs=[], outputs=[index_result]
                ).then(get_library_stats, inputs=[], outputs=[stats_md])

        demo.load(get_library_stats, inputs=[], outputs=[stats_md])

    return demo


def _format_gallery(
    results,
    nginx_url = None,
):
    if not results:
        return []
    items = []
    for r in results:
        if nginx_url:
            src = nginx_url + r['filename']
        else:
            src = os.path.join(IMAGE_DIR, r['filename'])
        label = f"相似度: {r['distance']:.4f}"
        items.append((src, label))
    return items
