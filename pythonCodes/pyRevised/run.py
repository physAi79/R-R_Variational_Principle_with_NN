import subprocess
import sys

# 运行 a.py，并等待其执行结束
subprocess.run([sys.executable, "anharmonic_domain_grid_test_1.2.py"], check=True)

# a.py 成功运行结束后，再运行 b.py
subprocess.run([sys.executable, "anharmonic_W_test_1.2.py"], check=True)