"""
素材入库流程模块
扫描本地图片目录 -> 批量向量化 -> 写入 Milvus Lite。
"""

import glob
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Set

from PIL import Image

from config import IMAGE_DIR, MAX_BATCH_SIZE, SUPPORTED_FORMATS

logger = logging.getLogger(__name__)


class ImageIndexer:
    """图片素材入库器。

    依赖注入: embedding_model 和 milvus_client，方便测试和替换。

    用法:
        indexer = ImageIndexer(embedder, db)
        result = indexer.index_all(progress_callback=my_callback)
    """

    def __init__(self, embedding_model: Any, milvus_client: Any):
        self._embedder = embedding_model
        self._db = milvus_client

    def scan_new_images(self) -> List[str]:
        """扫描 IMAGE_DIR 下所有支持格式的图片，过滤已入库的。

        Returns:
            未入库的图片绝对路径列表。
        """
        # 收集所有支持格式的图片
        all_images: List[str] = []
        for fmt in SUPPORTED_FORMATS:
            pattern = os.path.join(IMAGE_DIR, f"*{fmt}")
            all_images.extend(glob.glob(pattern))
            # 也处理大写扩展名
            pattern_upper = os.path.join(IMAGE_DIR, f"*{fmt.upper()}")
            all_images.extend(glob.glob(pattern_upper))

        all_images = sorted(set(all_images))

        # 获取已入库的文件名集合
        try:
            existing = self._db.get_all_filenames()
        except Exception:
            logger.warning("无法获取已入库列表，将全部扫描", exc_info=True)
            existing = set()

        # 用相对路径做去重（相对于 IMAGE_DIR）
        new_images = []
        for abs_path in all_images:
            rel_path = os.path.relpath(abs_path, IMAGE_DIR)
            if rel_path not in existing:
                new_images.append(abs_path)

        logger.info(
            "扫描完成: 共 %d 张图片，新增 %d 张，跳过 %d 张已入库",
            len(all_images),
            len(new_images),
            len(all_images) - len(new_images),
        )
        return new_images

    def _index_single(self, img_path: str) -> Optional[Dict[str, Any]]:
        """单张图片向量化，返回入库 record dict 或 None（失败时）。"""
        try:
            img = Image.open(img_path).convert("RGB")
            vec = self._embedder.encode_image(img)
            file_size = os.path.getsize(img_path)
            rel_path = os.path.relpath(img_path, IMAGE_DIR)
            return {
                "filename": rel_path,
                "pic_vec": vec,
                "ocr_text": "",
                "file_size": file_size,
            }
        except Exception:
            logger.warning("图片处理失败，跳过: %s", img_path, exc_info=True)
            return None

    def index_all(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        batch_size: int = MAX_BATCH_SIZE,
    ) -> Dict[str, int]:
        """执行全量增量入库。

        Args:
            progress_callback: 进度回调 (已处理数, 总数)。
            batch_size: 每批处理的图片数。

        Returns:
            {"new": N, "skipped": M, "errors": E}
        """
        new_images = self.scan_new_images()
        if not new_images:
            logger.info("没有新图片需要入库")
            return {"new": 0, "skipped": 0, "errors": 0}

        total = len(new_images)
        added = 0
        errors = 0
        batch: List[Dict[str, Any]] = []

        for i, img_path in enumerate(new_images):
            record = self._index_single(img_path)
            if record is None:
                errors += 1
                if progress_callback:
                    progress_callback(i + 1, total)
                continue

            batch.append(record)

            if len(batch) >= batch_size or i == total - 1:
                try:
                    self._db.insert(batch)
                    added += len(batch)
                    logger.debug("批次入库: %d 张", len(batch))
                except Exception:
                    logger.error("批次入库失败", exc_info=True)
                    errors += len(batch)
                batch = []

            if progress_callback:
                progress_callback(i + 1, total)

        # 确保索引已创建
        try:
            self._db.create_index()
        except Exception:
            logger.warning("索引创建失败（可能已存在）", exc_info=True)

        result = {"new": added, "skipped": total - added - errors, "errors": errors}
        logger.info("入库完成: 新增 %d, 跳过 %d, 错误 %d", added, result["skipped"], errors)
        return result