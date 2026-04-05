# Edge Inference — Qwen3-VL 端侧 VLM

在 Android 手机上运行 Qwen3-VL-2B：**文本 (MLC-LLM + OpenCL GPU) + 视觉 (ONNX Runtime CPU)**。

## 项目结构

```
edge_inference/
├── setup.sh                    # 🔧 跨平台一键环境配置 (clone + patch + python)
├── compile_android_gpu.sh      # 📦 编译模型 + 构建 APK + 部署到手机
├── mlc-package-config.json     # 模型编译配置
│
├── patches/                    # 🩹 对 mlc-llm / TVM 的所有补丁
│   ├── mlc_llm_vlm.patch       #    C++ 核心: PrecomputedEmbedding, OpenCL Cache
│   ├── tvm_build_fixes.patch   #    TVM Python: __slots__ fix, LenientVerifyMemory, LowerTVMBuiltin
│   └── android_build_gradle.patch  # Gradle: ONNX Runtime 依赖
│
├── android/                    # 📱 自定义 Android Kotlin 源码
│   ├── VisionProcessor.kt     #    ONNX vision tower + projector 管道
│   └── AppViewModel.kt        #    VLM 消息构建 + 性能日志
│
├── artifacts/                  # 模型产物 (不入 git, 通过 pipeline 生成)
│   ├── llm/mlc-q4f16_0/       #    量化后的 text 权重 + config
│   └── vision/                #    vision_tower.onnx + projector_resampler.onnx
│
├── Qwen3-2B/                   # 原始模型目录 (缺失时自动从 ModelScope 下载)
├── run_local_pipeline.sh       # PC 端本地推理测试
├── run_local_pipeline.py       # PC 端推理入口
├── export_qwen3_vl_vision_projector_fp16.py  # ONNX 导出脚本
├── prepare_qwen3_vl_fp16_q4f16.py            # 权重重打包脚本
└── print_qwen3_vl_structure.py               # 模型结构打印
```

## 快速开始 (新机器迁移)

### 前置依赖

| 依赖            | macOS                                                             | Linux                              | Windows                                 |
| --------------- | ----------------------------------------------------------------- | ---------------------------------- | --------------------------------------- |
| conda/miniconda | `brew install miniconda`                                          | [官方安装](https://docs.conda.io/) | [官方安装](https://docs.conda.io/)      |
| Android NDK r25 | Android Studio / `sdkmanager`                                     | 同左                               | 同左                                    |
| Rust (stable)   | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh` | 同左                               | [rustup-init.exe](https://rustup.rs/)   |
| cmake ≥ 3.24    | `brew install cmake`                                              | `apt install cmake`                | Visual Studio / scoop                   |
| Java 17 (JDK)   | `brew install temurin@17`                                         | `apt install openjdk-17-jdk`       | [Temurin](https://adoptium.net/)        |
| git             | 内置                                                              | `apt install git`                  | [Git for Windows](https://git-scm.com/) |

### 一键配置

```bash
cd edge_inference

# 0. 安装基础工具 (conda, NDK, Rust, cmake, Java 17, git)
bash install_deps.sh        # 全部安装
bash install_deps.sh check  # 仅检查已安装状态

# 1. 完整环境配置 (clone mlc-llm → 应用补丁 → 安装 Python 包 → libtvm 链接)
bash setup.sh

# 2. 生成模型产物 (ONNX 导出 + 权重量化, 缺失模型会自动下载)
bash run_local_pipeline.sh

# 3. 编译 + 构建 APK + 部署到手机
bash compile_android_gpu.sh
```

### 分步执行

```bash
# 仅 clone mlc-llm 并 checkout 到锁定版本
bash setup.sh clone

# 仅应用补丁 + 复制 Android 源码
bash setup.sh patch

# 仅安装 Python 包
bash setup.sh python

# 仅配置 libtvm 符号链接
bash setup.sh libtvm

# 验证环境是否完整
bash setup.sh verify
```

## 编译和部署

```bash
# 完整流程: package → libs → APK → deploy
bash compile_android_gpu.sh

# 仅重建 APK (Kotlin 改动后)
FORCE=1 bash compile_android_gpu.sh apk

# 仅部署到手机 (APK + 权重)
bash compile_android_gpu.sh deploy

# 仅推送权重 (APK 已安装时)
bash compile_android_gpu.sh push-weights
```

## 核心架构

```
┌─ Phone (Android) ──────────────────────────────┐
│                                                 │
│  Camera / Gallery                               │
│       ↓ (Bitmap)                                │
│  VisionProcessor.kt (ONNX Runtime CPU)          │
│    ├── vision_tower.onnx  [128,1024] float16    │
│    └── projector.onnx     [32,2048]  float16    │
│       ↓ (Base64 embedding)                      │
│  AppViewModel.kt                                │
│    ├── <|vision_start|> + embedding + <|vision_end|> + prompt │
│       ↓ (JSON message)                          │
│  MLC-LLM Engine (C++ / OpenCL GPU)              │
│    ├── conv_template.cc → Base64 decode         │
│    ├── data.cc → PrecomputedEmbeddingData        │
│    ├── model.cc → EmbeddingPassthrough           │
│    └── function_table.cc → OpenCL kernel cache   │
│       ↓                                         │
│  Text generation (qwen3 q4f16_0, 28 layers)     │
│                                                 │
└─────────────────────────────────────────────────┘
```

## 补丁详细说明

### mlc_llm_vlm.patch (C++ 核心)

| 文件                                  | 改动                                                   |
| ------------------------------------- | ------------------------------------------------------ |
| `cpp/serve/data.h`                    | 新增 `PrecomputedEmbeddingDataNode` 类                 |
| `cpp/serve/data.cc`                   | 实现构造函数 + `GetEmbedding()`                        |
| `cpp/serve/model.h`                   | 新增虚函数 `EmbeddingPassthrough()`                    |
| `cpp/serve/model.cc`                  | 实现 embedding 直通逻辑                                |
| `cpp/json_ffi/conv_template.cc`       | 支持 `precomputed_embedding` 内容类型 (Base64 float16) |
| `cpp/json_ffi/openai_api_protocol.cc` | 修复 JSON Stringify 对 string 值加引号问题             |
| `cpp/serve/request.cc`                | token 计数支持 PrecomputedEmbeddingData                |
| `cpp/serve/function_table.cc`         | OpenCL kernel 二进制缓存持久化                         |

### tvm_build_fixes.patch (TVM 编译修复)

| 文件                           | 改动                                               |
| ------------------------------ | -------------------------------------------------- |
| `python/tvm/__init__.py`       | Patch `_ObjectSlotsMeta` 自动添加 `__dict__` slots |
| `python/tvm/s_tir/pipeline.py` | `_LenientVerifyMemory`: 跳过无线程绑定的 GPU 函数  |
| `python/tvm/tirx/pipeline.py`  | `LowerTVMBuiltin` 加入 device passes               |

### android_build_gradle.patch

添加 `com.microsoft.onnxruntime:onnxruntime-android:1.18.0` 依赖。

## 版本锁定

| 组件                 | 版本 / Commit                               |
| -------------------- | ------------------------------------------- |
| mlc-llm              | `fcce2cc3`                                  |
| tvm (submodule)      | `7d4a238db`                                 |
| mlc-ai-nightly-cpu   | `0.20.dev912`                               |
| mlc-llm-nightly-cpu  | `0.20.dev156`                               |
| apache-tvm-ffi       | `0.1.10rc1`                                 |
| ONNX Runtime Android | `1.18.0`                                    |
| Android NDK          | r25                                         |
| Java                 | 17 (Temurin)                                |
| 量化方案             | q4f16_0                                     |
| 模型                 | Qwen3-VL-2B (text config: 28L, 2048 hidden) |

## 设备测试记录

| 指标          | 数值                                     |
| ------------- | ---------------------------------------- |
| 设备          | Vivo V2183A (天玑 9000 / Mali-G710 MC10) |
| 文本权重      | ~940MB (q4f16_0, 20 shards)              |
| ONNX 视觉模型 | 613MB + 50MB                             |
| OpenCL 缓存   | 798KB                                    |
| 首次 TTFT     | ~59s (无缓存, JIT 编译)                  |
| 缓存后 TTFT   | ~13s                                     |
| Decode 速度   | 6.8-10.1 tok/s                           |

## 本地一键 Pipeline（PC 端测试）

1. 导出 vision/projector ONNX（缺失时）
2. 运行 vision -> projector ONNX smoke test
3. 重打包 text-only 权重（缺失时）
4. 执行 `mlc_llm convert_weight` 生成 q4f16_0（缺失时）
5. 执行 `mlc_llm gen_config`（缺失时）
6. 执行 CPU 编译生成动态库（缺失时）
7. 使用 `MLCEngine` 做一次本地文本生成 smoke test
