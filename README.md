# 双臂主动观察与视觉伺服抓取仿真

双 S1 机械臂小车的离线 MuJoCo 项目。右臂腕部 D405 模型主动选择观察位，左臂用夹爪与目标的相对位姿进行视觉伺服。v17 在下降前联合选择抓取方向和观察位，并在失视时暂停下降、恢复视野。

| 文件 | 用途 |
| --- | --- |
| `run_s1.py` | 批量评测入口 |
| `run_joint_benchmark.py` | 生成配对样本并运行基线和优化策略 |
| `joint_observer.py` | 联合规划、可见性约束与主动观察控制 |
| `cart_grasp.py`、`cart_safety.py` | 整车抓取和几何约束 |
| `d405_sensor.py`、`models/active_*.xml` | 合成视觉与四种测试场景 |
| `tools/audit_joint_results.py` | 核对配对样本和结果 |

## 复现实验

建议在 Linux 上使用 Python 3.10+ 与支持 EGL 的 MuJoCo 渲染环境。执行前需准备你有权使用的机器人模型。`models/active_*.xml` 引用 `models/s1_robot.xml`。可使用同一套整车模型，或由 `build_cart_models.py` 根据以下输入生成。

- `cart_inputs/urdf/robot.urdf` 和 `cart_inputs/meshes/` 下的原始整车几何。
- `cart_inputs/source_manifest.json`，其 `sha256` 字段按相对路径记录源文件校验值。
- `s1_inputs/urdf/S1_urdf.srdf` 中的 S1 碰撞对配置。

原试验使用的整车 CAD、关联网格和完整原始轨迹不随仓库分发。`cart_model_manifest.json` 保留了原始输入的校验值以便比对。不同机器人模型的结果需要重新评估。

```bash
python -m pip install -r requirements.txt
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python build_cart_models.py
python run_s1.py --policy both --out joint_compare_results
python tools/audit_joint_results.py --out joint_compare_results --formal
```

原项目记录的 400 次配对试验中，基线策略成功 170/200，联合优化策略成功 198/200。两种策略各用了四种物体，每种 50 个随机样本。结果来自离线仿真。项目不连接真机控制接口。

原创代码采用 MIT 许可证。机器人模型、厂商资料和其他外部资源由各自权利人授权。
