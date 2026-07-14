"""
Milvus Lite 向量数据库封装
提供建库、插入、检索、统计等操作，使用嵌入式 Milvus Lite。
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional, Set

from pymilvus import DataType, MilvusClient

logger = logging.getLogger(__name__)


class MilvusClientWrapper:
    """Milvus Lite 客户端封装。

    使用本地 SQLite 文件作为存储后端，无需 Docker 或服务端。

    用法:
        client = MilvusClientWrapper()
        client.create_collection()
        client.insert([{"filename": "a.jpg", "pic_vec": [...], ...}])
        results = client.search(query_vec, top_k=10)
    """

    def __init__(self, db_path: Optional[str] = None, collection_name: Optional[str] = None):
        from config import COLLECTION_NAME, MILVUS_DB_FILE

        self._db_path = db_path or MILVUS_DB_FILE
        self._collection_name = collection_name or COLLECTION_NAME

        # 确保数据目录存在
        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)

        self._client = MilvusClient(uri=self._db_path)
        logger.info("Milvus Lite 已连接: %s", self._db_path)

    # ---- Collection 管理 ----

    def create_collection(self, drop_if_exists: bool = False) -> None:
        """创建 picseek 向量集合（幂等）。"""
        if self._client.has_collection(self._collection_name):
            if drop_if_exists:
                self._client.drop_collection(self._collection_name)
                logger.info("已删除旧 collection: %s", self._collection_name)
            else:
                logger.info("Collection 已存在: %s", self._collection_name)
                return

        schema = self._client.create_schema(
            auto_id=True,
            enable_dynamic_field=False,
        )
        schema.add_field(
            field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True
        )
        schema.add_field(
            field_name="filename", datatype=DataType.VARCHAR, max_length=512
        )
        schema.add_field(
            field_name="pic_vec", datatype=DataType.FLOAT_VECTOR, dim=768
        )
        schema.add_field(
            field_name="ocr_text",
            datatype=DataType.VARCHAR,
            max_length=2048,
            default_value="",
        )
        schema.add_field(
            field_name="file_size", datatype=DataType.INT64, default_value=0
        )
        schema.add_field(
            field_name="created_at", datatype=DataType.INT64, default_value=0
        )

        self._client.create_collection(
            collection_name=self._collection_name,
            schema=schema,
        )
        logger.info("Collection 已创建: %s", self._collection_name)

    def create_index(self) -> None:
        """为 pic_vec 字段创建 HNSW 索引（IP 度量）。幂等：已存在则跳过。"""
        # 检查索引是否已存在
        try:
            indexes = self._client.list_indexes(self._collection_name)
            if "pic_vec" in indexes:
                logger.info("HNSW 索引已存在，跳过创建")
                return
        except Exception:
            pass  # 首次创建时可能抛异常，继续创建
        """为 pic_vec 字段创建 HNSW 索引（IP 度量）。"""
        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="pic_vec",
            index_type="HNSW",
            metric_type="IP",
            params={"M": 16, "efConstruction": 200},
        )
        self._client.create_index(
            collection_name=self._collection_name,
            index_params=index_params,
        )
        logger.info("HNSW 索引已创建 (IP, M=16, efConstruction=200)")

    def drop_collection(self) -> None:
        """删除 collection，用于 --reset-db。"""
        if self._client.has_collection(self._collection_name):
            self._client.drop_collection(self._collection_name)
            logger.info("Collection 已删除: %s", self._collection_name)

    # ---- 数据操作 ----

    def insert(self, records: List[Dict[str, Any]]) -> int:
        """批量插入记录。

        Args:
            records: 记录列表，每条包含:
                - filename: str, 图片文件名
                - pic_vec: list[float] / np.ndarray, 768 维向量
                - ocr_text: str (可选, 默认 "")
                - file_size: int (可选, 默认 0)
                - created_at: int (可选, 默认当前时间戳)

        Returns:
            插入的记录数。
        """
        if not records:
            return 0

        now = int(time.time())
        data: List[Dict[str, Any]] = []
        for r in records:
            vec = r["pic_vec"]
            if hasattr(vec, "tolist"):
                vec = vec.tolist()
            data.append({
                "filename": str(r["filename"]),
                "pic_vec": vec,
                "ocr_text": str(r.get("ocr_text", "")),
                "file_size": int(r.get("file_size", 0)),
                "created_at": int(r.get("created_at", now)),
            })

        result = self._client.insert(
            collection_name=self._collection_name,
            data=data,
        )
        count = result.get("insert_count", len(data))
        logger.info("插入 %d 条记录", count)
        return int(count)

    def search(
        self, query_vec: Any, top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """向量相似度检索。

        Args:
            query_vec: 768 维查询向量 (list 或 np.ndarray)。
            top_k: 返回结果数。

        Returns:
            [{"filename": str, "distance": float}, ...]，按相似度降序。
        """
        if hasattr(query_vec, "tolist"):
            query_vec = query_vec.tolist()

        self._client.load_collection(self._collection_name)

        results = self._client.search(
            collection_name=self._collection_name,
            data=[query_vec],
            limit=top_k,
            output_fields=["filename"],
            search_params={"metric_type": "IP", "params": {"ef": 64}},
        )

        if not results or not results[0]:
            return []

        return [
            {"filename": hit["entity"]["filename"], "distance": float(hit["distance"])}
            for hit in results[0]
        ]

    def get_all_filenames(self) -> Set[str]:
        """获取已入库的所有文件名集合（用于去重）。"""
        self._client.load_collection(self._collection_name)

        try:
            count = self.get_count()
            if count == 0:
                return set()

            results = self._client.query(
                collection_name=self._collection_name,
                filter="id >= 0",
                output_fields=["filename"],
                limit=count,
            )
            return {r["filename"] for r in results}
        except Exception:
            logger.warning("获取文件名列表失败", exc_info=True)
            return set()

    def get_count(self) -> int:
        """返回当前图库中的总图片数。"""
        try:
            stats = self._client.get_collection_stats(self._collection_name)
            return stats.get("row_count", 0)
        except Exception:
            return 0

    def close(self) -> None:
        """关闭连接。"""
        self._client.close()
        logger.info("Milvus Lite 连接已关闭")