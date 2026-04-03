#!/bin/bash
# ============================================================
# compile_android_gpu.sh
# 面向 Android GPU (OpenCL) 编译 Qwen3 q4f16_0 模型,
# 构建 MLCChat APK, 推送到手机进行端侧推理测试
#
# 完整流程:
#   1. mlc_llm package  — 编译模型 → libmodel_android.a
#   2. prepare_libs.py  — cmake 交叉编译 JNI 原生库
#   3. gradlew          — 构建 APK
#   4. bundle_weight.py — 安装 APK + 推送权重到手机
# ============================================================
set -euo pipefail

# Rust 国内镜像源 (中科大)
export RUSTUP_DIST_SERVER=https://mirrors.ustc.edu.cn/rust-static
export RUSTUP_UPDATE_ROOT=https://mirrors.ustc.edu.cn/rust-static/rustup

# 加载 rustup 管理的 Rust 环境
source "$HOME/.cargo/env" 2>/dev/null || true

# Java 17 — Gradle 8.x 不兼容 Java 24+, cmake 生成的 jar 也需要 ≤ Java 21
if [[ -d "/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home" ]]; then
  export JAVA_HOME="/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home"
elif [[ -n "${JAVA_HOME:-}" ]]; then
  :  # 用户自定义
else
  echo "[WARN] 未找到 Java 17, 使用系统默认 Java (可能导致 Gradle 构建失败)"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# -------------------- 可配置变量 --------------------
MLC_SOURCE="${MLC_LLM_SOURCE_DIR:-$HOME/mlc-llm}"
MLCCHAT_DIR="${MLC_SOURCE}/android/MLCChat"
PKG_CONFIG="${SCRIPT_DIR}/mlc-package-config.json"

# 本地已有的模型产物 (通过 run_local_pipeline.sh 生成)
LOCAL_MODEL_DIR="${SCRIPT_DIR}/artifacts/llm/mlc-q4f16_0"

QUANT="q4f16_0"
MODEL_TYPE="qwen3"

# NDK — mlc4j 构建需要 ANDROID_NDK 环境变量
NDK_HOME="${ANDROID_NDK_HOME:-${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/25.2.9519653}}"
export ANDROID_NDK="${NDK_HOME}"
export ANDROID_NDK_HOME="${NDK_HOME}"

# Rust aarch64-linux-android target (Homebrew Rust 内置支持, 无需 rustup)
# 让 cargo 找到 NDK linker
HOST_TAG="darwin-x86_64"
[[ "$(uname -s)" == "Linux" ]] && HOST_TAG="linux-x86_64"
NDK_LINKER="${NDK_HOME}/toolchains/llvm/prebuilt/${HOST_TAG}/bin/aarch64-linux-android24-clang"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${NDK_LINKER}"

# TVM_NDK_CC — mlc_llm package 内部 TVM 需要此变量来交叉编译静态库
export TVM_NDK_CC="${NDK_HOME}/toolchains/llvm/prebuilt/${HOST_TAG}/bin/aarch64-linux-android24-clang++"

# 编译 overrides — 端侧内存有限
OVERRIDES="context_window_size=2048;prefill_chunk_size=128;max_batch_size=1"

# -------------------- 子命令 --------------------
ACTION="${1:-all}"

usage() {
  cat <<EOF
用法: $0 [all|package|libs|apk|deploy|push-weights]

  all            完整流程: package → libs → apk → deploy (默认)
  package        mlc_llm package — 编译模型为 Android 静态库
  libs           交叉编译 JNI 原生库 (libtvm4j_runtime_packed.so)
  apk            Gradle 构建 APK
  deploy         安装 APK + 推送权重到手机
  push-weights   仅推送权重到手机 (APK 已安装时)

环境变量:
  MLC_LLM_SOURCE_DIR   MLC-LLM 源码路径 (默认: ~/mlc-llm)
  ANDROID_NDK_HOME     Android NDK 路径
  ADB_SERIAL           指定 adb 设备序列号 (多设备时使用)
  FORCE                设为 1 强制重新执行所有步骤
  JAVA_HOME            JDK 路径 (Gradle 需要)
EOF
  exit 0
}

[[ "${ACTION}" == "-h" || "${ACTION}" == "--help" ]] && usage

# -------------------- 工具函数 --------------------
info()  { echo -e "\033[1;34m[INFO]\033[0m $*"; }
ok()    { echo -e "\033[1;32m[OK]\033[0m $*"; }
warn()  { echo -e "\033[1;33m[WARN]\033[0m $*"; }
err()   { echo -e "\033[1;31m[ERROR]\033[0m $*" >&2; }

ADB_CMD="adb"
[[ -n "${ADB_SERIAL:-}" ]] && ADB_CMD="adb -s ${ADB_SERIAL}"

check_adb() {
  if ! command -v adb &>/dev/null; then
    err "adb 未找到, 请确保 Android SDK platform-tools 在 PATH 中"
    exit 1
  fi
  if ! ${ADB_CMD} devices 2>/dev/null | grep -qw "device"; then
    err "未检测到已连接的 Android 设备"
    echo "  请检查: USB 连接 + 开发者选项 + USB 调试授权"
    exit 1
  fi
  local dev
  dev=$(${ADB_CMD} devices | grep -w "device" | head -1 | awk '{print $1}')
  info "已连接设备: ${dev}"
}

check_prereqs() {
  local ok=true

  if [[ ! -d "${MLC_SOURCE}" ]]; then
    err "MLC-LLM 源码不存在: ${MLC_SOURCE}"
    echo "  设置 MLC_LLM_SOURCE_DIR 环境变量或 clone 到 ~/mlc-llm"
    ok=false
  fi
  if [[ ! -d "${NDK_HOME}" ]]; then
    err "Android NDK 不存在: ${NDK_HOME}"
    ok=false
  fi
  if ! command -v cmake &>/dev/null; then
    err "cmake 未找到"
    ok=false
  fi
  if ! command -v cargo &>/dev/null; then
    err "cargo (Rust) 未找到"
    ok=false
  fi
  if [[ ! -f "${LOCAL_MODEL_DIR}/mlc-chat-config.json" ]]; then
    err "本地模型配置不存在: ${LOCAL_MODEL_DIR}/mlc-chat-config.json"
    echo "  请先运行: bash run_local_pipeline.sh"
    ok=false
  fi

  ${ok} || exit 1
  ok "前置检查通过"
}

# -------------------- 0. 生成 mlc-package-config.json --------------------
generate_package_config() {
  info "生成 mlc-package-config.json..."

  # 使用本地已转换的模型, 指向本地路径而非 HF
  cat > "${PKG_CONFIG}" <<JSONEOF
{
  "device": "android",
  "model_list": [
    {
      "model": "${LOCAL_MODEL_DIR}",
      "model_id": "qwen3-2b-${QUANT}",
      "estimated_vram_bytes": 2000000000,
      "bundle_weight": true,
      "overrides": {
        "prefill_chunk_size": 128,
        "context_window_size": 2048
      }
    }
  ]
}
JSONEOF
  ok "配置已写入: ${PKG_CONFIG}"
  cat "${PKG_CONFIG}"
}

# -------------------- 1. mlc_llm package --------------------
do_package() {
  info "========== Step 1: mlc_llm package =========="

  local dist_dir="${MLCCHAT_DIR}/dist"
  local lib_marker="${dist_dir}/lib/libmodel_android.a"

  if [[ -f "${lib_marker}" && "${FORCE:-0}" != "1" ]]; then
    ok "已存在 libmodel_android.a, 跳过 package (FORCE=1 重新执行)"
    return
  fi

  generate_package_config

  python -m mlc_llm package \
    --package-config "${PKG_CONFIG}" \
    --mlc-llm-source-dir "${MLC_SOURCE}" \
    --output "${dist_dir}"

  ok "package 完成"

  # package 内部已完成: 模型编译 + prepare_libs (JNI .so) + 安装到 dist/
  # 检查关键产物
  local so_marker="${dist_dir}/lib/mlc4j/output/arm64-v8a/libtvm4j_runtime_packed.so"
  if [[ -f "${so_marker}" ]]; then
    ok "libtvm4j_runtime_packed.so 已生成"
    ls -lh "${so_marker}"
  else
    warn "libtvm4j_runtime_packed.so 未在预期位置, 检查日志"
  fi
}

# -------------------- 2. 编译原生库 (已由 package 内部完成) --------------------
do_libs() {
  info "========== Step 2: 检查 JNI 原生库 =========="

  local so_file="${MLCCHAT_DIR}/dist/lib/mlc4j/output/arm64-v8a/libtvm4j_runtime_packed.so"
  if [[ -f "${so_file}" ]]; then
    ok "libtvm4j_runtime_packed.so 已存在 (由 package 步骤生成)"
    ls -lh "${so_file}"
  else
    err "libtvm4j_runtime_packed.so 未找到, 请先执行 package 步骤"
    exit 1
  fi
}

# -------------------- 3. Gradle 构建 APK --------------------
do_apk() {
  info "========== Step 3: Gradle 构建 APK =========="

  local apk_release="${MLCCHAT_DIR}/app/build/outputs/apk/release/app-release-unsigned.apk"
  local apk_debug="${MLCCHAT_DIR}/app/build/outputs/apk/debug/app-debug.apk"

  if [[ -f "${apk_release}" && "${FORCE:-0}" != "1" ]]; then
    ok "已存在 release APK, 跳过 (FORCE=1 重新构建)"
    return
  fi

  # 确保 dist/lib/mlc4j 存在 (Gradle settings.gradle 引用)
  local mlc4j_dist="${MLCCHAT_DIR}/dist/lib/mlc4j"
  if [[ ! -d "${mlc4j_dist}" ]]; then
    info "创建 mlc4j dist symlink..."
    mkdir -p "${MLCCHAT_DIR}/dist/lib"
    ln -snf "${MLC_SOURCE}/android/mlc4j" "${mlc4j_dist}"
  fi

  # 确保 mlc4j output 目录有编译产物
  local mlc4j_output="${MLC_SOURCE}/android/mlc4j/output"
  local mlc4j_build_output="${MLC_SOURCE}/android/mlc4j/build/output"
  if [[ -d "${mlc4j_build_output}" && ! -d "${mlc4j_output}/arm64-v8a" ]]; then
    info "链接 mlc4j build output..."
    mkdir -p "${mlc4j_output}"
    cp -R "${mlc4j_build_output}"/* "${mlc4j_output}/"
  fi

  pushd "${MLCCHAT_DIR}" > /dev/null

  # 优先构建 release, 失败回退 debug
  info "构建 release APK..."
  if ./gradlew assembleRelease --no-daemon 2>&1; then
    ok "Release APK 构建成功"
    ls -lh "${apk_release}" 2>/dev/null || true
  else
    warn "Release 构建失败, 尝试 debug..."
    ./gradlew assembleDebug --no-daemon
    ok "Debug APK 构建成功"
    ls -lh "${apk_debug}" 2>/dev/null || true
  fi

  popd > /dev/null
}

# -------------------- 4. 部署到手机 --------------------
do_deploy() {
  info "========== Step 4: 部署到手机 =========="
  check_adb

  local apk_signed="${MLCCHAT_DIR}/app/build/outputs/apk/release/app-release-signed.apk"
  local apk_unsigned="${MLCCHAT_DIR}/app/build/outputs/apk/release/app-release-unsigned.apk"
  local apk_debug="${MLCCHAT_DIR}/app/build/outputs/apk/debug/app-debug.apk"
  local apk=""

  if [[ -f "${apk_signed}" ]]; then
    apk="${apk_signed}"
  elif [[ -f "${apk_unsigned}" ]]; then
    # 自动签名 unsigned APK (用 debug keystore)
    info "对 unsigned APK 进行签名..."
    local build_tools_dir
    build_tools_dir=$(find "${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}/build-tools" -name "apksigner" 2>/dev/null | sort -V | tail -1 | xargs dirname)
    if [[ -n "${build_tools_dir}" && -f "$HOME/.android/debug.keystore" ]]; then
      local aligned="/tmp/app-release-aligned.apk"
      "${build_tools_dir}/zipalign" -f 4 "${apk_unsigned}" "${aligned}"
      "${build_tools_dir}/apksigner" sign --ks "$HOME/.android/debug.keystore" --ks-pass pass:android --out "${apk_signed}" "${aligned}"
      rm -f "${aligned}"
      apk="${apk_signed}"
      ok "APK 签名完成"
    else
      warn "未找到 apksigner 或 debug.keystore, 尝试直接安装 unsigned APK"
      apk="${apk_unsigned}"
    fi
  elif [[ -f "${apk_debug}" ]]; then
    apk="${apk_debug}"
  else
    err "APK 未找到, 请先执行 apk 步骤"
    exit 1
  fi

  info "安装 APK: $(basename "${apk}")"
  ${ADB_CMD} install -r "${apk}"
  ok "APK 安装完成"

  # 推送权重
  do_push_weights
}

# -------------------- 4b. 推送权重 --------------------
do_push_weights() {
  info "========== 推送模型权重到手机 =========="
  check_adb

  # MLCChat app 的模型存储路径
  local REMOTE_APP_DIR="/storage/emulated/0/Android/data/ai.mlc.mlcchat/files"
  local REMOTE_MODEL="${REMOTE_APP_DIR}/qwen3-2b-${QUANT}"
  local REMOTE_TMP="/data/local/tmp/qwen3-2b-${QUANT}"

  # bundle 目录 (mlc_llm package 输出)
  local bundle_dir="${MLCCHAT_DIR}/dist/bundle/qwen3-2b-${QUANT}"

  # 确定权重来源: 优先用 package 的 bundle, 其次用本地模型目录
  local weight_src=""
  if [[ -d "${bundle_dir}" ]]; then
    weight_src="${bundle_dir}"
    info "使用 package bundle 目录: ${weight_src}"
  elif [[ -d "${LOCAL_MODEL_DIR}" ]]; then
    weight_src="${LOCAL_MODEL_DIR}"
    info "使用本地模型目录: ${weight_src}"
  else
    err "未找到模型权重"
    exit 1
  fi

  # 修复 mlc-chat-config.json: 将 context/prefill/batch 降到端侧合理值
  # (mlc_llm package 编译时用了 overrides 但未更新 bundle config)
  local config_file="${weight_src}/mlc-chat-config.json"
  if [[ -f "${config_file}" ]]; then
    info "修复 mlc-chat-config.json (context=2048, prefill=128, batch=1)..."
    python3 -c "
import json, sys
with open('${config_file}') as f:
    c = json.load(f)
c['context_window_size'] = 2048
c['prefill_chunk_size'] = 128
c['model_config']['context_window_size'] = 2048
c['model_config']['prefill_chunk_size'] = 128
c['model_config']['max_batch_size'] = 1
with open('${config_file}', 'w') as f:
    json.dump(c, f, indent=2)
    f.write('\n')
print('Config fixed.')
"
  fi

  # 先推到 /data/local/tmp (速度快), 再 mv 到 app 目录
  info "推送到 /data/local/tmp..."
  ${ADB_CMD} push "${weight_src}" "${REMOTE_TMP}"

  info "移动到 app 数据目录..."
  ${ADB_CMD} shell "mkdir -p '${REMOTE_APP_DIR}'"
  ${ADB_CMD} shell "rm -rf '${REMOTE_MODEL}'" 2>/dev/null || true
  ${ADB_CMD} shell "mv '${REMOTE_TMP}' '${REMOTE_MODEL}'"

  echo ""
  info "手机端模型目录:"
  ${ADB_CMD} shell "ls -lh '${REMOTE_MODEL}/'" 2>/dev/null | head -20
  echo ""

  local total_size
  total_size=$(${ADB_CMD} shell "du -sh '${REMOTE_MODEL}'" 2>/dev/null | awk '{print $1}')
  ok "权重推送完成, 手机端占用: ${total_size:-unknown}"

  # 推送 ONNX 视觉模型 (VLM 支持)
  local vision_dir="${SCRIPT_DIR}/artifacts/vision"
  local vision_tower="${vision_dir}/vision_tower.onnx"
  local projector="${vision_dir}/projector_resampler.onnx"
  if [[ -f "${vision_tower}" && -f "${projector}" ]]; then
    info "推送 ONNX 视觉模型到手机..."
    ${ADB_CMD} push "${vision_tower}" "${REMOTE_MODEL}/vision_tower.onnx"
    ${ADB_CMD} push "${projector}" "${REMOTE_MODEL}/projector_resampler.onnx"
    ok "ONNX 视觉模型推送完成 (VLM 已启用)"
  else
    info "未找到 ONNX 视觉模型, 跳过 VLM 支持"
  fi

  echo ""
  info "现在可以打开手机上的 MLCChat app 进行推理测试"
  info "模型名称: qwen3-2b-${QUANT}"
}

# -------------------- 主流程 --------------------
case "${ACTION}" in
  all)
    check_prereqs
    do_package
    do_libs
    do_apk
    do_deploy
    ;;
  package)
    check_prereqs
    do_package
    ;;
  libs)
    check_prereqs
    do_libs
    ;;
  apk)
    do_apk
    ;;
  deploy)
    do_deploy
    ;;
  push-weights)
    do_push_weights
    ;;
  *)
    err "未知操作: ${ACTION}"
    usage
    ;;
esac

echo ""
ok "========== 完成 =========="
