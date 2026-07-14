"""pkg_resources shim for setuptools >= 67 compatibility."""
import sys as _sys  # noqa: E402
import types as _types

try:
    import pkg_resources  # noqa: F401
except ImportError:
    _mod = _types.ModuleType("pkg_resources")
    _mod.__version__ = "0.0.0"
    def declare_namespace(name: str) -> None:
        pass
    _mod.declare_namespace = declare_namespace
    _sys.modules["pkg_resources"] = _mod
"""
M2-Encoder 多模态嵌入模型封装
提供图片和文本的统一向量化接口，输出 768 维 L2 归一化向量。
"""

import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import List, Optional, Union  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

logger = logging.getLogger(__name__)


class M2Embedding:
    """M2-Encoder-0.4B 封装，CPU-only 推理。

    单例模式：全局只需一个实例，模型加载耗时约 30-60 秒（CPU）。

    用法:
        model = M2Embedding()
        text_vec = model.encode_text("海边日落")         # np.ndarray[768]
        img_vec = model.encode_image(pil_image)           # np.ndarray[768]
        img_vecs = model.encode_images_batch(paths)       # np.ndarray[N, 768]
    """

    def __init__(
        self,
        model_config_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        device: str = "cpu",
    ):
        self._device = device
        self._model = None
        self._tokenizer = None
        self._img_processor = None
        self._logit_scale = None

        # 延迟加载 config（避免循环导入）
        from config import (
            ANTMMF_ROOT,
            EMBEDDING_DIM,
            FLASH_ATTN,
            M2_ENCODER_DIR,
            MODEL_CONFIG_PATH,
            MODEL_SCOPE_CACHE,
            PRECISION,
        )

        self._config_path = model_config_path or MODEL_CONFIG_PATH
        self._cache_dir = cache_dir or MODEL_SCOPE_CACHE
        self._antmmf_root = ANTMMF_ROOT
        self._m2_encoder_dir = M2_ENCODER_DIR
        self._embedding_dim = EMBEDDING_DIM
        self._flash_attn = FLASH_ATTN
        self._precision = PRECISION

        self._load_model()

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def _load_model(self) -> None:
        """加载 M2-Encoder 模型，CPU 模式。"""
        # 设置 ModelScope 缓存到 D 盘
        os.environ["MODELSCOPE_CACHE"] = self._cache_dir

        # 添加框架路径
        if self._antmmf_root not in sys.path:
            sys.path.insert(0, self._antmmf_root)
        if self._m2_encoder_dir not in sys.path:
            sys.path.insert(0, self._m2_encoder_dir)

        from vlmo.utils.beit_utils import load_from_config

        # 读取配置，CPU 下必须关闭 flash_attn
        with open(self._config_path, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        cfg_dict["flash_attn"] = self._flash_attn
        cfg_dict["precision"] = self._precision

        # chdir 到 M2_Encoder 目录（tokenizer 相对路径依赖）
        original_cwd = os.getcwd()
        os.chdir(self._m2_encoder_dir)

        try:
            logger.info("正在加载 M2-Encoder-0.4B 模型（CPU，预计 30-60 秒）...")
            model, (tokenizer, img_processor) = load_from_config(cfg_dict)
            model.to(self._device).eval()
            self._model = model
            self._tokenizer = tokenizer
            self._img_processor = img_processor
            self._logit_scale = model.logit_scale.exp().item()
            logger.info("M2-Encoder 模型加载完成")
        finally:
            os.chdir(original_cwd)

    def encode_image(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        """单张图片编码。

        Args:
            image: PIL.Image 对象或图片文件路径。

        Returns:
            768 维 L2 归一化向量，shape (768,)。
        """
        if isinstance(image, (str, Path)):
            pil_img = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            raise TypeError(f"image 应为 PIL.Image 或路径，收到 {type(image)}")

        img_tensor = self._img_processor(pil_img).unsqueeze(0)
        img_data = {"image": [img_tensor.to(self._device)]}

        with torch.no_grad():
            features = self._model.infer_image(img_data)["cls_vlffn_feats"]
            features = F.normalize(features, dim=-1)
            return features.cpu().numpy()[0]

    def encode_text(self, text: str) -> np.ndarray:
        """单条文本编码。

        Args:
            text: 输入文本（中文/英文均可）。

        Returns:
            768 维 L2 归一化向量，shape (768,)。
        """
        txt_encoding = self._tokenizer(
            [text],
            padding="max_length",
            truncation=True,
            max_length=self._model.hparams.config["max_text_len"],
            return_special_tokens_mask=True,
        )
        txt_data = {
            "text_ids": torch.tensor(txt_encoding["input_ids"]).to(self._device),
            "text_masks": torch.tensor(txt_encoding["attention_mask"]).to(self._device),
            "text_labels": None,
        }
        with torch.no_grad():
            features = self._model.infer_text(txt_data)["cls_vlffn_feats"]
            features = F.normalize(features, dim=-1)
            return features.cpu().numpy()[0]

    def encode_images_batch(
        self, image_paths: List[Union[str, Path]]
    ) -> np.ndarray:
        """批量图片编码。

        Args:
            image_paths: 图片文件路径列表。

        Returns:
            [N, 768] 的 L2 归一化向量矩阵。
        """
        embeddings = []
        for path in image_paths:
            try:
                vec = self.encode_image(path)
                embeddings.append(vec)
            except Exception:
                logger.warning("图片编码失败，填充零向量: %s", path, exc_info=True)
                embeddings.append(np.zeros(self._embedding_dim, dtype=np.float32))
        return np.stack(embeddings, axis=0)