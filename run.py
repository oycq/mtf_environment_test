"""环境检测快速入门入口：判断标定板是否摆正 + 曝光合适，并弹窗显示结果图。

    python run.py                      # 默认跑 data/down_left.pgm
    python run.py data/front_left.pgm  # 指定一张图
"""

import sys

import cv2

from environment_test import run_all_checks, METRIC_NAMES

image_path = sys.argv[1] if len(sys.argv) > 1 else "data/down_left.pgm"

passed, image, params = run_all_checks(image_path)

print(f"pass : {passed}")
for name, val in zip(METRIC_NAMES, params):
    print(f"  {name:12s} = {val:.4f}")

cv2.imshow("environment_test", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
