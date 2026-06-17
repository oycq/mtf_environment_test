"""命令行入口：调用 environment_test 包，打印判定 + 数据，并保存/显示结果图。

用法::

    python run.py good/front_left.pgm
    python run.py bad/down_left.pgm  --no-show       # 只保存不弹窗

结果图默认保存到 ``result/<图名>_env_test.png``。
"""

import os
import sys

import cv2

from environment_test import run_all_checks, METRIC_NAMES


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    flags = {a for a in sys.argv[1:] if a.startswith("-")}
    if not args:
        print("用法: python run.py <图像路径> [--no-show]")
        return 1

    image_path = args[0]
    passed, image, params = run_all_checks(image_path)

    print(f"pass   : {passed}")
    print("params :")
    for name, val in zip(METRIC_NAMES, params):
        print(f"    {name:12s} = {val:.4f}")

    out_dir = "result"
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(out_dir, f"{stem}_env_test.png")
    cv2.imwrite(out_path, image)
    print(f"image  : {out_path}")

    if "--no-show" not in flags:
        cv2.imshow("environment_test", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
