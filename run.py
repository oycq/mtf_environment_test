"""环境检测快速入门入口：判断标定板是否摆正 + 曝光合适，并弹窗显示结果图。

    python run.py                      # 默认跑 data/down_left.pgm
    python run.py data/front_left.pgm  # 指定一张图
"""

import sys

import cv2

from environment_test import run_all_checks, METRIC_NAMES

# 解析命令行参数：有传图片路径就用传入的，否则用默认图
image_path = sys.argv[1] if len(sys.argv) > 1 else "data/down_left.pgm"

# 执行全部环境检测，返回是否通过、带标注的结果图、各项指标数值
passed, image, params = run_all_checks(image_path)

# 打印检测结论与每一项指标的具体数值
print(f"pass : {passed}")
for name, val in zip(METRIC_NAMES, params):
    print(f"  {name:12s} = {val:.4f}")

# 弹窗显示结果图，按任意键关闭窗口
cv2.imshow("environment_test", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
