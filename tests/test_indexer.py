"""ImageIndexer 模块测试。"""

import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, r"D:\Best_TV\PicSeek")


class FakeEmbedder:
    """轻量 fake embedder，避免加载真实模型。"""
    def encode_image(self, img):
        return np.ones(768, dtype=np.float32) / np.sqrt(768)

    def encode_images_batch(self, paths):
        return np.array([self.encode_image(None) for _ in paths])


@pytest.fixture
def tmp_db():
    tmpdir = tempfile.mkdtemp()
    db_path = os.path.join(tmpdir, "test.db")
    from database.milvus_client import MilvusClientWrapper
    c = MilvusClientWrapper(db_path=db_path, collection_name="test_picseek")
    c.create_collection(drop_if_exists=True)
    yield c
    c.close()
    time.sleep(1.0)
    try:
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception:
        pass


@pytest.fixture
def tmp_image_dir():
    tmpdir = tempfile.mkdtemp()
    # 创建 3 张测试图片
    for i in range(3):
        img = Image.new("RGB", (100, 100), color=(i * 80, 100, 200))
        img.save(os.path.join(tmpdir, f"test_{i}.jpg"))
    yield tmpdir
    try:
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception:
        pass


class TestImageIndexer:
    def test_scan_new_images_all_new(self, tmp_db, tmp_image_dir, monkeypatch):
        monkeypatch.setattr("pipeline.indexer.IMAGE_DIR", tmp_image_dir)
        from pipeline.indexer import ImageIndexer
        indexer = ImageIndexer(FakeEmbedder(), tmp_db)
        new = indexer.scan_new_images()
        assert len(new) == 3

    def test_scan_skips_existing(self, tmp_db, tmp_image_dir, monkeypatch):
        monkeypatch.setattr("pipeline.indexer.IMAGE_DIR", tmp_image_dir)
        # 先入库一张
        tmp_db.insert([{
            "filename": "test_0.jpg",
            "pic_vec": np.ones(768, dtype=np.float32) / np.sqrt(768),
            "file_size": 0,
        }])
        from pipeline.indexer import ImageIndexer
        indexer = ImageIndexer(FakeEmbedder(), tmp_db)
        new = indexer.scan_new_images()
        assert len(new) == 2  # 跳过已存在的 test_0.jpg

    def test_index_all_counts(self, tmp_db, tmp_image_dir, monkeypatch):
        monkeypatch.setattr("pipeline.indexer.IMAGE_DIR", tmp_image_dir)
        monkeypatch.setattr("pipeline.indexer.MAX_BATCH_SIZE", 2)
        from pipeline.indexer import ImageIndexer
        indexer = ImageIndexer(FakeEmbedder(), tmp_db)
        result = indexer.index_all(batch_size=2)
        assert result["new"] == 3
        assert result["errors"] == 0
        assert tmp_db.get_count() == 3

    def test_index_all_idempotent(self, tmp_db, tmp_image_dir, monkeypatch):
        monkeypatch.setattr("pipeline.indexer.IMAGE_DIR", tmp_image_dir)
        from pipeline.indexer import ImageIndexer
        indexer = ImageIndexer(FakeEmbedder(), tmp_db)
        indexer.index_all()
        # 第二次入库应无新增
        result = indexer.index_all()
        assert result["new"] == 0

    def test_progress_callback(self, tmp_db, tmp_image_dir, monkeypatch):
        monkeypatch.setattr("pipeline.indexer.IMAGE_DIR", tmp_image_dir)
        monkeypatch.setattr("pipeline.indexer.MAX_BATCH_SIZE", 1)
        from pipeline.indexer import ImageIndexer
        indexer = ImageIndexer(FakeEmbedder(), tmp_db)
        calls = []
        def cb(done, total):
            calls.append((done, total))
        indexer.index_all(progress_callback=cb, batch_size=1)
        assert len(calls) == 3
        assert calls[-1] == (3, 3)

    def test_empty_directory(self, tmp_db, monkeypatch):
        tmpdir = tempfile.mkdtemp()
        monkeypatch.setattr("pipeline.indexer.IMAGE_DIR", tmpdir)
        from pipeline.indexer import ImageIndexer
        indexer = ImageIndexer(FakeEmbedder(), tmp_db)
        result = indexer.index_all()
        assert result == {"new": 0, "skipped": 0, "errors": 0}
        shutil.rmtree(tmpdir, ignore_errors=True)