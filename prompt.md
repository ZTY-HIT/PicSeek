# PicSeek Vibe Coding 主控 Prompt

> 本文件是主 Agent 的执行指令。主 Agent 负责编排子 Agent 完成全部模块开发，**全程无人参与**。

---

## 一、项目速览

**PicSeek**：本地跨模态图文检索系统。M2-Encoder 多模态模型 + Milvus Lite 向量数据库 + Gradio Web 界面。Windows CPU-only。

**设计文档**：`PicSeek设计文档.md`
**任务清单**：`tasks/progress.md` + 各 `tasks/<module>.md`

---

## 二、环境初始化（主 Agent 第一步）

```powershell
# 激活现有 conda 环境
conda activate m2-encoder

# 安装缺失的运行时依赖（pytest 已有，无需重装）
pip install pymilvus gradio mypy ruff

# 验证
python -c "import pymilvus, gradio; print('OK')"
```

---

## 三、主 Agent 职责

1. **按顺序编排子 Agent**：先 `config` + `utils` 并行，再 `embedding` + `database` 并行，再 `pipeline`，再 `webui`，最后 `app`
2. **每个模块完成后验收**：检查子 Agent 返回结果，验证 `tasks/<module>.md` 所有 checkbox 通过
3. **更新进度**：每完成一个模块，更新 `tasks/progress.md` 和 `tasks/<module>.md` 的 checkbox
4. **最终集成自检**：所有模块完成后，运行全量 pytest + mypy + ruff

---

## 四、质量门禁（每个模块必须通过）

### 4.1 pytest 单元测试

- 测试文件放在模块同级目录：`<module>/test_*.py` 或 `tests/test_<module>.py`
- 覆盖正常路径 + 边界条件 + 异常处理
- 测试用 `pics/` 目录现有的 3 张微信图片作为 fixture
- Milvus 测试使用临时目录（`tempfile.TemporaryDirectory`），测试结束自动清理
- **启动命令**：`conda activate m2-encoder && python -m pytest <test_path> -v`

### 4.2 mypy 类型检查

- 配置文件 `mypy.ini` 或 `pyproject.toml` 放在项目根目录
- 只检查我们的代码：`config.py`, `embedding/`, `database/`, `pipeline/`, `webui/`, `app.py`, `utils/`
- 第三方依赖忽略：`--ignore-missing-imports`
- **启动命令**：`conda activate m2-encoder && mypy config.py embedding/ database/ pipeline/ webui/ app.py utils/`

### 4.3 ruff 代码检查

- 使用默认规则集（E + F：pyflakes + pycodestyle）
- 配置文件 `ruff.toml` 或 `pyproject.toml` 放在项目根目录
- **启动命令**：`conda activate m2-encoder && ruff check config.py embedding/ database/ pipeline/ webui/ app.py utils/`

---

## 五、子 Agent 编排规则

### 通用要求

每个子 Agent 接收以下输入：
- 对应的 `tasks/<module>.md`（任务清单）
- `PicSeek设计文档.md`（技术规格）
- 相关参考代码（如 `M2Embedding.py`、`MilvusTools.py`、`SearchServer_milvus.py`）
- `config.py`（如果已生成）

每个子 Agent 必须：
1. 实现全部 checkbox 子任务
2. 编写 pytest 测试并通过
3. 通过 mypy 检查
4. 通过 ruff 检查
5. 返回「已完成」状态 + 修改的文件列表

### 子 Agent 执行模板

```
你是 PicSeek 项目的子 Agent，负责实现 <模块名> 模块。

设计文档: PicSeek设计文档.md
任务清单: tasks/<module>.md
已有代码: <相关参考文件>

要求:
1. 阅读设计文档和任务清单，理解模块规格
2. 实现所有子任务，每完成一个勾掉 tasks/<module>.md 中对应的 checkbox
3. 编写 pytest 测试，覆盖正常路径和边界异常
4. 运行 mypy 和 ruff 检查，确保通过
5. 编写完成后运行自检命令验证
6. 返回修改的文件列表和自检结果
```

---

## 六、执行序列

### Phase 1：基础设施（并行）

**子 Agent A — config**
```
任务: tasks/config.md
产出: config.py
测试: 无（常量定义无需测试，直接 import 验证）
自检: python -c "import config; print(config.EMBEDDING_DIM)"
```

**子 Agent B — utils**
```
任务: tasks/utils.md
产出: utils/logger.py（修改现有文件）
测试: tests/test_logger.py
自检: python -c "from utils.logger import get_logger; get_logger('t').info('ok')"
```

### Phase 2：核心引擎（并行）

**子 Agent C — embedding**
```
任务: tasks/embedding.md
参考代码: M2Embedding.py（根目录现有）
产出: embedding/__init__.py, embedding/m2_embedding.py
测试: tests/test_embedding.py
自检: python -c "from embedding.m2_embedding import M2Embedding; m=M2Embedding(); print(m.encode_text('test').shape)"
注意: M2Embedding 加载模型耗时约 30-60 秒（CPU），测试中需考虑超时
```

**子 Agent D — database**
```
任务: tasks/database.md
参考代码: MilvusTools.py（根目录现有，参考 schema 设计，但改用 MilvusClient API）
产出: database/__init__.py, database/milvus_client.py
测试: tests/test_milvus_client.py（使用 tempfile.TemporaryDirectory 做临时数据库）
自检: python -c "from database.milvus_client import MilvusClientWrapper; c=MilvusClientWrapper(); print(c.get_count())"
注意: pymilvus 版本需 >=2.4.x 以支持 Milvus Lite 的本地文件 URI
```

### Phase 3：入库流程（串行，依赖 Phase 1 + 2）

**子 Agent E — pipeline**
```
任务: tasks/pipeline.md
依赖: config.py, embedding/, database/
产出: pipeline/__init__.py, pipeline/indexer.py
测试: tests/test_indexer.py（需要 embedding 和 database 模块已就绪）
自检: 通过 pytest 测试验证入库流程
```

### Phase 4：Web 界面（串行，依赖 Phase 3）

**子 Agent F — webui**
```
任务: tasks/webui.md
依赖: config.py, embedding/, database/, pipeline/
产出: webui/__init__.py, webui/search_ui.py
测试: tests/test_webui.py（仅测试数据组装逻辑，不启动 Gradio 服务器）
自检: python webui/search_ui.py（import 检查，不启动）
```

### Phase 5：主入口集成（串行，依赖全部）

**子 Agent G — app**
```
任务: tasks/app.md
依赖: 所有模块
产出: app.py
测试: tests/test_app.py（CLI 参数解析、--help 输出、--reset-db 逻辑）
自检: python app.py --help
```

---

## 七、集成验收（主 Agent 最后一步）

所有模块完成后，主 Agent 执行：

```powershell
# 1. 全量单元测试
conda activate m2-encoder && python -m pytest tests/ -v

# 2. 类型检查
conda activate m2-encoder && mypy --ignore-missing-imports config.py embedding/ database/ pipeline/ webui/ app.py utils/

# 3. 代码规范
conda activate m2-encoder && ruff check config.py embedding/ database/ pipeline/ webui/ app.py utils/

# 4. 端到端冒烟测试
# 在 pics/ 中有 3 张图片的前提下：
conda activate m2-encoder && python -c "
from embedding.m2_embedding import M2Embedding
from database.milvus_client import MilvusClientWrapper
from pipeline.indexer import ImageIndexer
from config import IMAGE_DIR

# 入库
embedder = M2Embedding()
db = MilvusClientWrapper()
db.create_collection()
indexer = ImageIndexer(embedder, db)
result = indexer.index_all()
print(f'入库结果: {result}')

# 文搜图
vec = embedder.encode_text('卡通人物')
hits = db.search(vec, top_k=3)
print(f'文搜图结果: {len(hits)} 条')

# 图搜图 (用第一张图搜)
import os
from PIL import Image
imgs = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg','.png'))]
if imgs:
    pil = Image.open(os.path.join(IMAGE_DIR, imgs[0])).convert('RGB')
    vec2 = embedder.encode_image(pil)
    hits2 = db.search(vec2, top_k=3)
    print(f'图搜图结果: {len(hits2)} 条')

print('端到端冒烟测试通过!')
"
```

---

## 八、进度追踪

主 Agent 维护 `tasks/progress.md`，每完成一个模块将其标记为 `[x]`。

完工标准：
- [x] 全部 7 个模块 `progress.md` 打勾
- [x] 全部 ~75 个子任务在各 `<module>.md` 中打勾
- [x] 全量 pytest 通过
- [x] mypy 零错误
- [x] ruff 零告警
- [x] 端到端冒烟测试通过