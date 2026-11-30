"""
Python 3.12+ 兼容补丁（无关业务逻辑）
jieba 在导入时会 `import pkg_resources`，而系统自带的旧版 pkg_resources
在 Python 3.13 上会引用已被移除的 `pkgutil.ImpImporter`，导致 import jieba 直接崩溃。
这里在导入 jieba 之前把缺失的属性补回去，属于幂等操作，重复导入无副作用。
"""
import pkgutil

if not hasattr(pkgutil, "ImpImporter"):
    class _ImpImporter:  # noqa: D401
        def __init__(self, path=None):
            self.path = path

    pkgutil.ImpImporter = _ImpImporter

if not hasattr(pkgutil, "ImpLoader"):
    class _ImpLoader:
        def __init__(self, *args, **kwargs):
            pass

    pkgutil.ImpLoader = _ImpLoader
