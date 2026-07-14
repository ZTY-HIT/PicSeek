# utils 模块任务

- [x] 修改 `utils/logger.py`：默认 `DEFAULT_LOG_DIR` 改为 `Windows 路径`（使用 `os.path.join(PROJECT_ROOT, "logs")` 或接收参数）
- [x] 确认 `RotatingFileHandler` 在 Windows 下正常写入（encoding="utf-8"）
- [x] 移除 `__main__` 中的示例代码或改为 Windows 可用版本
- [x] 自检：`python -c "from utils.logger import get_logger; log = get_logger('test'); log.info('hello')"` 能正常输出并写入日志文件
