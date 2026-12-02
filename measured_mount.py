"""S1 provisional mount profile and retained RGBD intrinsics. No hardware imports."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
PROFILE=ROOT/'measured_mount_profile.json'
def load_profile():return json.loads(PROFILE.read_text(encoding='utf-8'))
def intrinsics():return np.asarray(load_profile()['K_render'],float)
if __name__=='__main__':print(json.dumps(load_profile(),ensure_ascii=False,indent=2))
