# embedding 模块任务

- [x] 创建 `embedding/__init__.py`（空或导出 `M2Embedding`）
- [x] 创建 `embedding/m2_embedding.py`，定义 `M2Embedding` 类
- [x] `__init__` 中设置 `MODELSCOPE_CACHE` 环境变量
- [x] `__init__` 中添加 `sys.path`（`ANTMMF_ROOT`, `M2_ENCODER_DIR`）
- [x] `__init__` 中 `os.chdir` 到 `M2_ENCODER_DIR`，加载模型，恢复 `cwd`
- [x] `__init__` 中读取 JSON 配置，覆盖 `flash_attn=False`, `precision=32`
- [x] `__init__` 调用 `load_from_config(cfg_dict)` 获取 `model, (tokenizer, img_processor)`
- [x] `__init__` 中 `model.to("cpu").eval()`
- [x] 实现 `encode_image(pil_image)` 方法：预处理 -> 推理 -> L2归一化 -> 返回 `np.ndarray[768]`
- [x] 实现 `encode_text(text)` 方法：tokenize -> 推理 -> L2归一化 -> 返回 `np.ndarray[768]`
- [x] 实现 `encode_images_batch(image_paths)` 方法：批量图片路径 -> `np.ndarray[N, 768]`
- [x] 自检：`python -c "from embedding.m2_embedding import M2Embedding; m = M2Embedding(); print(m.encode_text('test').shape)"` 输出 `(768,)`
