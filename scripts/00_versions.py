import sys, platform
import cv2, numpy, pandas, scipy, matplotlib, pingouin, mediapipe
lines = [f"python {sys.version.split()[0]}", f"platform {platform.platform()}"]
for m in (mediapipe, cv2, numpy, pandas, scipy, matplotlib, pingouin):
    lines.append(f"{m.__name__} {m.__version__}")
open("outputs/versions.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
