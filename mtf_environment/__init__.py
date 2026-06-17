"""
mtf_environment
===============

MTF / 清晰度测试「拍摄环境是否摆正」自动检测库。

输入一张梯形标定板图像 -> 输出 (passed, image, params)：

  - passed : bool，标定板是否摆正到位（可以开始 MTF 清晰度测试）
  - image  : BGR ndarray，左侧标定可视化 + 右侧产测项目面板
  - params : 一组 metric 数值，顺序见 :data:`mtf_environment._runner.METRIC_NAMES`

核心思想（不需要相机内参，对桶形畸变鲁棒）：
  标定板每个梯形真实大小相同 => 图像中梯形「视在大小」随位置的变化
  只来自两类原因 —— ① 镜头径向畸变（绕图心径向对称）、
  ② 姿态没摆正（透视前缩，表现为方向性线性梯度）。
  拟合「梯形相对面积 vs 归一化位置」的直线，其斜率即倾斜程度；
  斜率越接近 0 越摆正。阈值：|slope| < 0.3 判为摆正。
  另叠加曝光检测：面积最大梯形的平均亮度需落在 [140, 220]。

用法::

    from mtf_environment import run_all_checks

    passed, image, params = run_all_checks("board.pgm")
    # passed : bool
    # image  : np.ndarray (H, W, 3) BGR，可直接 cv2.imshow / cv2.imwrite
    # params : list[float]
    #          [slope_x, slope_y, slope_max, brightness, n_cells]
"""

from ._runner import run_all_checks, METRIC_NAMES

__all__ = ["run_all_checks", "METRIC_NAMES"]
