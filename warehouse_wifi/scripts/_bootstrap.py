"""解释器引导：-I 隔离模式下显式补回受信的项目根与用户 site-packages。

仅用于本仓库自有代码；仿真不读取任何外部下载文件。
"""
import os
import site
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# -I 会屏蔽用户 site-packages（numpy 装在这里），显式补回
for p in site.getusersitepackages(), *site.getsitepackages():
    if p and os.path.isdir(p) and p not in sys.path:
        sys.path.append(p)
