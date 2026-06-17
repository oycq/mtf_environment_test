"""
environment_test
================

清晰度测试「拍摄环境是否摆正」自动检测库。

输入一张梯形标定板图像 -> 输出 (passed, image, params)：

  - passed : bool，标定板是否摆正到位（可以开始清晰度测试）
  - image  : BGR ndarray，左侧标定可视化 + 右侧产测项目面板
  - params : 一组 metric 数值，顺序见 :data:`environment_test._runner.METRIC_NAMES`

核心思想（不需要相机内参，对桶形畸变鲁棒）：
  标定板每个梯形真实大小相同 => 相机摆正时，图像中各梯形面积应处处相等。
  一旦相机歪了，就会出现透视「近大远小」：近的一侧梯形大、远的一侧小，
  面积沿倾斜方向呈方向性线性渐变。于是「检测摆正」= 检测「梯形面积是否
  沿水平 / 垂直方向出现近大远小」：
    · 水平近大远小（左右一边大一边小）=> 左右没对正（yaw）；
    · 垂直近大远小（上下一边大一边小）=> 上下没对正（pitch）。
  做法是拟合「梯形相对面积 vs 归一化位置」的直线，其斜率即「近大远小」程度
  （也就是倾斜程度），斜率越接近 0 越摆正。阈值：|slope| < 0.3 判为摆正。
  注：镜头径向畸变是绕图心径向对称的，不会形成方向性渐变，故被天然排除。
  另叠加曝光检测：最亮梯形的平均亮度需落在合理区间。

用法::

    from environment_test import run_all_checks

    passed, image, params = run_all_checks("board.pgm")
    # passed : bool
    # image  : np.ndarray (H, W, 3) BGR，可直接 cv2.imshow / cv2.imwrite
    # params : list[float]
    #          [slope_x, slope_y, brightness, n_cells]
"""

from ._runner import run_all_checks, METRIC_NAMES

__all__ = ["run_all_checks", "METRIC_NAMES"]
