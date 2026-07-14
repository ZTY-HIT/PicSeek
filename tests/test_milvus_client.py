"""MilvusClientWrapper 模块测试。使用临时目录避免污染生产数据。"""

import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pytest

sys.path.insert(0, r"D:\Best_TV\PicSeek")

from database.milvus_client import MilvusClientWrapper


@pytest.fixture
def client():
    """每个测试使用独立的临时数据库。"""
    tmpdir = tempfile.mkdtemp()
    db_path = os.path.join(tmpdir, "test.db")
    c = MilvusClientWrapper(db_path=db_path, collection_name="test_picseek")
    c.create_collection(drop_if_exists=True)
    yield c
    c.close()
    time.sleep(1.0)
    try:
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception:
        pass


def _make_vec(seed: float = 0.5) -> np.ndarray:
    rng = np.random.RandomState(int(seed * 1000))
    vec = rng.randn(768).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _make_record(filename: str, seed: float = 0.5) -> dict:
    return {"filename": filename, "pic_vec": _make_vec(seed), "file_size": 1024}


class TestMilvusClientWrapper:
    def test_create_collection_idempotent(self, client):
        client.create_collection()
        client.create_collection()
        assert client.get_count() == 0

    def test_insert_and_count(self, client):
        client.create_index()
        client.insert([_make_record("a.jpg", 0.1), _make_record("b.jpg", 0.2)])
        assert client.get_count() == 2

    def test_insert_empty_list(self, client):
        count = client.insert([])
        assert count == 0
        assert client.get_count() == 0

    def test_search_returns_correct_count(self, client):
        client.create_index()
        records = [_make_record(f"img_{i}.jpg", i / 10.0) for i in range(10)]
        client.insert(records)
        results = client.search(_make_vec(0.25), top_k=5)
        assert len(results) == 5

    def test_search_results_have_filename_and_distance(self, client):
        client.create_index()
        client.insert([_make_record("test.png", 0.8)])
        results = client.search(_make_vec(0.8), top_k=1)
        assert len(results) == 1
        assert "filename" in results[0]
        assert "distance" in results[0]
        assert results[0]["filename"] == "test.png"

    def test_same_vector_returns_high_similarity(self, client):
        client.create_index()
        vec = _make_vec(0.5)
        client.insert([{"filename": "same.jpg", "pic_vec": vec}])
        results = client.search(vec, top_k=1)
        assert len(results) == 1
        assert results[0]["distance"] > 0.99

    def test_get_all_filenames(self, client):
        client.create_index()
        client.insert([_make_record("x.jpg", 0.1), _make_record("y.jpg", 0.2), _make_record("z.jpg", 0.3)])
        filenames = client.get_all_filenames()
        assert filenames == {"x.jpg", "y.jpg", "z.jpg"}

    def test_get_all_filenames_empty(self, client):
        filenames = client.get_all_filenames()
        assert filenames == set()

    def test_drop_collection(self, client):
        client.insert([_make_record("del.jpg", 0.1)])
        assert client.get_count() == 1
        client.drop_collection()
        assert not client._client.has_collection(client._collection_name)
        client.create_collection(drop_if_exists=True)
        assert client.get_count() == 0

    def test_search_empty_collection(self, client):
        results = client.search(_make_vec(0.5), top_k=5)
        assert results == []

    def test_drop_if_exists(self, client):
        client.insert([_make_record("old.jpg", 0.1)])
        assert client.get_count() == 1
        client.create_collection(drop_if_exists=True)
        assert client.get_count() == 0

    def test_ocr_text_default(self, client):
        client.insert([_make_record("ocr_test.jpg", 0.1)])
        filenames = client.get_all_filenames()
        assert "ocr_test.jpg" in filenames