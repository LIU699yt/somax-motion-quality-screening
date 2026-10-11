# `quality.json` 字段说明

每一个动作序列都会输出一个 `*.quality.json`。文件始终包含十项检查；即使某一项没有问题，它也会保留在 `checks` 中，并以 `"status": "normal"` 和空的 `events` 数组表示。

JSON 标准不支持注释。本文件以带 `//` 的 **JSONC 伪代码**说明字段含义；不要将下方内容直接当作 JSON 读取。

```jsonc
{
  "sequence_id": "s203/sequence",       // 序列的相对标识符
  "source": "/data/.../human.npz",      // 本次筛选实际读取的输入文件
  "num_frames": 3878,                     // 序列总帧数
  "fps": 30.0,                            // 帧率；事件帧号均以此序列为准
  "mode": "balanced",                    // 使用的筛选模式
  "warnings": [],                         // 非致命读取/输入警告；空数组表示没有警告

  "sequence_status": "review",           // 整条序列的汇总结论：pass / review / reject

  "checks": {
    "large_distortion": {                 // 1. 大型异常扭曲
      "status": "candidate",             // 功能级状态：normal / candidate / abnormal / unavailable / error
      "events": [                         // 此功能检出的事件；正常时必为 []
        {
          "start_frame": 1478,            // 事件的第一帧，0 起始计数
          "end_frame": 1479,              // 事件的最后一帧，含该帧
          "peak_frame": 1478,             // 风险分数最高、最适合作为代表图的帧
          "severity": "warning",         // warning 或 reject；reject 会使序列成为 reject
          "confidence": "medium",        // 对该结论的置信度：low / medium / high
          "metrics": {                    // 此事件实际触发的数值证据；不同功能字段不同
            "trigger_type": "rotation_jump",
            "trigger_joint_name": "RightFoot",
            "max_body_rotation_step_rad": 1.33,
            "pose_energy": 8.09
          }
        }
      ],
      "metrics": {                        // 整个序列在该功能上的汇总信息，不一定代表异常
        "max_pose_energy": 19.75,
        "max_body_rotation_step_rad": 1.76
      }
    },

    "self_penetration": {                 // 2. 人体自穿模
      "status": "normal",
      "events": [],
      "metrics": {
        "geometry_candidate_frames": [0, 300, 600] // 用于几何审计的帧，不等于发生穿模
      }
    },

    "skin_fold_bulge": {                  // 3. 糖纸效应、局部折痕/鼓包
      "status": "candidate",
      "events": [
        {
          "start_frame": 56,
          "end_frame": 56,
          "peak_frame": 56,
          "severity": "warning",
          "confidence": "medium",
          "metrics": {
            "joint_name": "LeftShin",    // 触发的关节/局部人体部位
            "bend_angle_rad": 2.88,
            "bad_face_fraction": 0.077,   // 局部网格中面积或边长异常的面比例
            "severe_face_count": 5        // 极端异常的局部面数量
          }
        }
      ]
    },

    "body_jitter": {                      // 4. 人体抖动
      "status": "normal",
      "events": []
    },

    "foot_slide": {                       // 5. 脚滑
      "status": "normal",
      "events": [],
      "metrics": {
        "ground_source": "estimated_from_feet", // 地面来自足部估计，而非明确元数据
        "posture_gate": "standing_walking_only"  // 仅检查站立/行走姿态
      }
    },

    "float": {                            // 6. 浮空
      "status": "normal",
      "events": []
    },

    "ground_penetration": {               // 7. 人体穿地
      "status": "normal",
      "events": []
    },

    "human_object_penetration": {         // 8. 人物—物体穿模
      "status": "unavailable",           // 没有可用物体网格时为 unavailable，不表示异常
      "events": [],
      "reason": "no loadable small-object meshes"
    },

    "object_jitter": {                    // 9. 物体抖动
      "status": "abnormal",
      "events": [
        {
          "start_frame": 1481,
          "end_frame": 1482,
          "peak_frame": 1482,
          "severity": "warning",
          "confidence": "high",
          "metrics": {
            "trigger_type": "extreme_rotation_jump",
            "rotation_step_rad": 2.02
          }
        }
      ]
    },

    "object_trajectory": {                // 10. 物体轨迹异常
      "status": "abnormal",
      "events": [
        {
          "start_frame": 1482,
          "end_frame": 1482,
          "peak_frame": 1482,
          "severity": "reject",          // 此字段使 sequence_status 成为 reject
          "confidence": "high",
          "metrics": {
            "normalized_trajectory_error": 1.01
          }
        }
      ]
    }
  }
}
```

## 状态的读取方式

### 功能级 `status`

- `normal`：该功能没有检出异常，`events` 为空。
- `candidate`：检出候选，通常需要人工查看图像或视频确认。
- `abnormal`：运动或轨迹指标已经足以认为存在异常。
- `unavailable`：缺少该功能必要输入，未执行检查；不能当作正常，也不能当作异常。
- `error`：该项计算失败，应检查输入或运行日志。

### 序列级 `sequence_status`

- `pass`：十项检查中没有 `candidate` 或 `abnormal`。`unavailable` 不会单独改变此状态。
- `review`：至少一个功能为 `candidate` 或带普通 `warning` 的 `abnormal`；需要人工判断是否保留该序列。
- `reject`：至少一个事件的 `severity` 为 `reject`；例如物体轨迹出现非法值、矩阵损坏或严重瞬移。

## 如何回答两个常见问题

1. **一条序列有哪些问题？** 遍历 `checks`，查看 `status` 不为 `normal` 的功能；其中 `unavailable` 应单独标为“未检查”。
2. **某个问题发生在什么位置？** 读取该功能的 `events`；`start_frame`、`end_frame` 是事件范围，`peak_frame` 是代表帧，`metrics` 说明触发原因与数值。
