# 清晰度测试 · 环境摆正检测

在做镜头清晰度测试前，先用一张「梯形标定板」照片自动判断**相机有没有摆正、曝光合不合适**。
摆正且曝光正常时才建议开始清晰度测试，避免因姿态/曝光问题污染清晰度数据。

输入一张标定板图 → 输出：

- `pass`：是否通过（已摆正 + 曝光正常）
- 一张可视化结果图（原图标注 + 斜率散点图 + 检测项目面板）
- 一组指标数值

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行

```bash
# 不传参数，默认跑 data/down_left.pgm
python run.py

# 指定一张图
python run.py data/front_left.pgm
```

### 3. 查看结果

- 运行后会**弹窗显示**可视化结果图（按任意键关闭）；
- 控制台同时打印判定结果和各项指标：

```
pass : False
  slope_x      = 0.4123
  slope_y      = 0.0521
  brightness   = 168.3000
  n_cells      = 42.0000
```

`data/` 目录里已附带几张示例图（`down_left.pgm` / `front_left.pgm` / `front_right.pgm` / `down_right.pgm`）可直接试。

---

## 工作原理

标定板上每个梯形格子**真实大小都一样**。但在照片里，各格子的「视在面积」会随位置变化，原因只有两类：

1. **镜头径向畸变**：绕图像中心径向对称，不代表没摆正；
2. **姿态没摆正**：相机相对标定板有倾斜时，会产生**透视前缩**，表现为面积沿某个方向**线性渐变**（一边大一边小）。

所以做法是：

1. 提取画面里所有干净的梯形格子（黑格 + 白格），算出每个格子的中心位置和面积；
2. 把「格子相对面积」对「归一化位置」做一次直线拟合，分别得到**水平斜率 `slope_x`** 和**垂直斜率 `slope_y`**；
3. 斜率越接近 0 越说明摆正。`|slope|` 超过阈值即判为没摆正。

> 这个方法**不需要相机内参**，对桶形畸变天然鲁棒（畸变是径向对称的，不会变成方向性的线性梯度）。

同时叠加一项**曝光检测**：取画面里最亮的那个梯形，统计它内部的平均灰度，要求落在合理区间内（过暗/过曝都判失败）。

### 判定指标与阈值

阈值集中配置在 `environment_test/thresholds.json`，可按需调整：

| 指标 | 含义 | 默认阈值 |
| --- | --- | --- |
| `slope_x` / `slope_y` | 相对面积 vs 位置的拟合斜率绝对值（水平 / 垂直） | `<= 0.3` |
| `brightness` | 最亮梯形内部平均灰度（曝光） | `130 ~ 210` |
| `n_cells` | 检测到的有效梯形数（保证检测有效性） | `>= 30` |

所有指标同时落在范围内才 `pass = True`。

### 结果图说明

从左到右：

1. **检测框**：原图叠加梯形轮廓（绿=白格 / 青=黑格，数字为面积），洋红描出「最亮梯形」，橙色虚线为 0.7 视场范围；
2. **散点图**：上=水平斜率、下=垂直斜率，绿线 OK / 红线 FAIL；
3. **检测面板**：各项指标的实测值、阈值与通过状态，以及总判定。

---

## 在自己的代码里调用

```python
from environment_test import run_all_checks, METRIC_NAMES

passed, image, params = run_all_checks("data/down_left.pgm")
# passed : bool
# image  : np.ndarray (H, W, 3) BGR，可直接 cv2.imwrite / cv2.imshow
# params : [slope_x, slope_y, brightness, n_cells]
print(dict(zip(METRIC_NAMES, params)))
```

---

## 目录结构

```
.
├── run.py                       # 命令行入口（快速入门）
├── requirements.txt             # 依赖
├── data/                        # 示例标定板图
└── environment_test/            # 核心检测库
    ├── __init__.py              # 对外接口 run_all_checks
    ├── _runner.py               # 算法实现 + 可视化
    └── thresholds.json          # 判定阈值配置
```
