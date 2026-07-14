"""webui 模块测试。仅测试数据组装逻辑，不启动 Gradio 服务器。"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, r"D:\Best_TV\PicSeek")


class FakeEmbedder:
    def encode_image(self, img):
        return np.ones(768, dtype=np.float32) / np.sqrt(768)

    def encode_text(self, text):
        return np.ones(768, dtype=np.float32) / np.sqrt(768)


class FakeDB:
    def __init__(self):
        self._count = 5

    def search(self, vec, top_k=20):
        return [
            {"filename": f"img_{i}.jpg", "distance": 1.0 - i * 0.05}
            for i in range(min(top_k, 3))
        ]

    def get_count(self):
        return self._count


class TestFormatGallery:
    def test_empty(self, monkeypatch):
        from webui.search_ui import _format_gallery
        result = _format_gallery([])
        assert result == []

    def test_normal(self, monkeypatch):
        monkeypatch.setattr("webui.search_ui.IMAGE_DIR", r"D:\test_pics")
        from webui.search_ui import _format_gallery
        result = _format_gallery([
            {"filename": "a.jpg", "distance": 0.95},
            {"filename": "b.jpg", "distance": 0.80},
        ])
        assert len(result) == 2
        assert result[0][0] == r"D:\test_pics\a.jpg"
        assert result[0][1] == "相似度: 0.9500"
        assert result[1][1] == "相似度: 0.8000"


class TestBuildUI:
    """验证 build_ui 能正常构造，不启动。"""

    def test_build_ui_returns_blocks(self):
        from webui.search_ui import build_ui
        demo = build_ui(FakeEmbedder(), FakeDB(), nginx_url=None)
        assert demo is not None
        # gr.Blocks 实例
        from gradio import Blocks
        assert isinstance(demo, Blocks)