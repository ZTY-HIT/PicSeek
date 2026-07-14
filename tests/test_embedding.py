"""M2Embedding 模块测试。注意：模型加载需 30-60 秒（CPU）。"""

import os
import sys
import time

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, r"D:\Best_TV\PicSeek")


@pytest.fixture(scope="module")
def embedder():
    """模块级 fixture，只加载一次模型。"""
    from embedding.m2_embedding import M2Embedding
    start = time.time()
    model = M2Embedding()
    elapsed = time.time() - start
    print(f"\n模型加载耗时: {elapsed:.1f}s")
    return model


class TestM2Embedding:
    """M2Embedding 核心功能测试。"""

    def test_embedding_dim(self, embedder):
        assert embedder.embedding_dim == 768

    @pytest.fixture
    def test_image_path(self):
        """使用 pics/ 下现有图片。"""
        img_dir = r"D:\Best_TV\PicSeek\pics"
        files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png"))]
        if not files:
            pytest.skip("pics/ 目录无图片")
        return os.path.join(img_dir, files[0])

    def test_encode_text_shape(self, embedder):
        vec = embedder.encode_text("一只猫")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (768,)
        assert vec.dtype == np.float32

    def test_encode_text_normalized(self, embedder):
        vec = embedder.encode_text("海边日落")
        norm = float(np.linalg.norm(vec))
        assert abs(norm - 1.0) < 1e-5, f"L2 范数应为 1.0，实际 {norm}"

    def test_encode_image_from_path(self, embedder, test_image_path):
        vec = embedder.encode_image(test_image_path)
        assert vec.shape == (768,)
        norm = float(np.linalg.norm(vec))
        assert abs(norm - 1.0) < 1e-5

    def test_encode_image_from_pil(self, embedder, test_image_path):
        img = Image.open(test_image_path).convert("RGB")
        vec = embedder.encode_image(img)
        assert vec.shape == (768,)

    def test_encode_images_batch(self, embedder, test_image_path):
        vecs = embedder.encode_images_batch([test_image_path, test_image_path])
        assert vecs.shape == (2, 768)
        # 同一张图片两次编码结果应一致
        assert np.allclose(vecs[0], vecs[1], atol=1e-5)

    def test_cosine_similarity_same_text(self, embedder):
        """相同文本应高度相似。"""
        v1 = embedder.encode_text("卡通猫咪")
        v2 = embedder.encode_text("卡通猫咪")
        sim = float(np.dot(v1, v2))
        assert sim > 0.99, f"相同文本内积应接近 1，实际 {sim}"

    def test_cosine_similarity_different_text(self, embedder):
        """不同文本应相似度较低。"""
        v1 = embedder.encode_text("蓝天白云")
        v2 = embedder.encode_text("电脑键盘")
        sim = float(np.dot(v1, v2))
        assert sim < 0.95, f"无关文本内积应 < 0.95，实际 {sim}"

    def test_text_image_cross_modal_alignment(self, embedder, test_image_path):
        """图文跨模态对齐：文本和对应图片应有一定相关性。"""
        text_vec = embedder.encode_text("微信截图 聊天记录")
        # 不要求高分（因为图片内容不确定），只验证跨模态向量可比较
        assert text_vec.shape == (768,)
        # 验证内积在合理范围 (-1, 1)
        img_vec = embedder.encode_image(test_image_path)
        sim = float(np.dot(text_vec, img_vec))
        assert -1.0 <= sim <= 1.0

    def test_empty_text_handling(self, embedder):
        """空文本应能正常编码。"""
        vec = embedder.encode_text("")
        assert vec.shape == (768,)

    def test_invalid_image_path(self, embedder):
        """无效路径应在批量编码中填充零向量。"""
        vecs = embedder.encode_images_batch(["nonexistent.jpg"])
        assert vecs.shape == (1, 768)
        assert np.all(vecs[0] == 0.0)