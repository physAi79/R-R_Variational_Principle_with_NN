import matplotlib.pyplot as plt
import matplotlib

# 方式1：设置全局字体
matplotlib.rcParams['font.family'] = ['WenQuanYi Micro Hei']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 方式2：使用 rc 函数
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei']
plt.rcParams['axes.unicode_minus'] = False

# 测试绘图
plt.figure(figsize=(8, 4))
plt.title('中文标题测试')
plt.xlabel('横坐标')
# plt.ylabel('纵坐标')
plt.ylabel("Ortho Loss"+ r'$\mathbf{\lambda\times\sum\left<\psi_i|\psi_n\right>^2}$', fontsize=9)
plt.plot([1, 2, 3], [1, 4, 9])
plt.show()
plt.savefig("aaa.pdf")