#!/bin/bash
# ============================================================
# setup.sh — Qwen3-VL Android VLM 项目一键环境配置
#
# 在新机器(macOS / Linux)上运行, 自动:
#   1. Clone mlc-llm (指定 commit)
#   2. 应用 C++ / TVM / Gradle 补丁
#   3. 复制自定义 Android 源码 (VisionProcessor, AppViewModel)
#   4. 安装 Python 依赖 (mlc-ai-nightly + mlc-llm dev)
#   5. 配置 TVM libtvm 符号链接 (nightly → source tree)
#
# 用法:
#   bash setup.sh              # 完整设置
#   bash setup.sh patch        # 仅应用补丁
#   bash setup.sh python       # 仅安装 Python 包
#   bash setup.sh libtvm       # 仅配置 libtvm 链接
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# -------------------- 版本锁定 --------------------
MLC_LLM_COMMIT="fcce2cc3"  # mlc-llm main
TVM_COMMIT="7d4a238db"      # tvm submodule
MLC_AI_NIGHTLY_VER="0.20.dev912"
MLC_LLM_NIGHTLY_VER="0.20.dev156"
TVM_FFI_VER="0.1.10rc1"

# -------------------- 可配置路径 --------------------
MLC_SOURCE="${MLC_LLM_SOURCE_DIR:-$HOME/mlc-llm}"
CONDA_ENV="${CONDA_ENV_NAME:-mlc-llm}"

# -------------------- 工具函数 --------------------
info()  { echo -e "\033[1;34m[INFO]\033[0m $*"; }
ok()    { echo -e "\033[1;32m[OK]\033[0m $*"; }
warn()  { echo -e "\033[1;33m[WARN]\033[0m $*"; }
err()   { echo -e "\033[1;31m[ERROR]\033[0m $*" >&2; }

detect_os() {
  case "$(uname -s)" in
    Darwin)  echo "macos" ;;
    Linux)   echo "linux" ;;
    MINGW*|MSYS*|CYGWIN*) echo "windows" ;;
    *)       echo "unknown" ;;
  esac
}

OS="$(detect_os)"
info "检测到操作系统: ${OS}"

# -------------------- 1. Clone mlc-llm --------------------
do_clone() {
  info "========== Step 1: Clone mlc-llm =========="

  if [[ -d "${MLC_SOURCE}/.git" ]]; then
    info "mlc-llm 已存在: ${MLC_SOURCE}"
    pushd "${MLC_SOURCE}" > /dev/null
    local current
    current=$(git rev-parse --short HEAD)
    if [[ "${current}" != "${MLC_LLM_COMMIT}"* ]]; then
      warn "当前 commit ${current} 与锁定版本 ${MLC_LLM_COMMIT} 不一致"
      info "正在 checkout 到 ${MLC_LLM_COMMIT}..."
      git fetch origin
      git checkout "${MLC_LLM_COMMIT}"
    fi
    popd > /dev/null
  else
    info "Cloning mlc-llm..."
    git clone --recursive https://github.com/mlc-ai/mlc-llm.git "${MLC_SOURCE}"
    pushd "${MLC_SOURCE}" > /dev/null
    git checkout "${MLC_LLM_COMMIT}"
    git submodule update --init --recursive
    popd > /dev/null
  fi

  # 确认 TVM 子模块版本
  pushd "${MLC_SOURCE}/3rdparty/tvm" > /dev/null
  local tvm_current
  tvm_current=$(git rev-parse --short HEAD)
  if [[ "${tvm_current}" != "${TVM_COMMIT}"* ]]; then
    warn "TVM commit ${tvm_current} 与锁定版本 ${TVM_COMMIT} 不一致"
    git checkout "${TVM_COMMIT}"
  fi
  popd > /dev/null

  ok "mlc-llm 源码就绪: ${MLC_SOURCE}"
}

# -------------------- 2. 应用补丁 --------------------
do_patch() {
  info "========== Step 2: 应用补丁 =========="

  local patch_dir="${SCRIPT_DIR}/patches"
  if [[ ! -d "${patch_dir}" ]]; then
    err "补丁目录不存在: ${patch_dir}"
    exit 1
  fi

  # 2a. C++ patches (mlc-llm 根目录)
  local cpp_patch="${patch_dir}/mlc_llm_vlm.patch"
  if [[ -f "${cpp_patch}" ]]; then
    info "应用 C++ 补丁 (PrecomputedEmbedding, OpenCL Cache, etc.)..."
    pushd "${MLC_SOURCE}" > /dev/null
    if git apply --check "${cpp_patch}" 2>/dev/null; then
      git apply "${cpp_patch}"
      ok "C++ 补丁已应用"
    else
      warn "C++ 补丁无法干净应用 (可能已应用过), 尝试 --3way..."
      git apply --3way "${cpp_patch}" 2>&1 || warn "部分 C++ 补丁可能需要手动解决冲突"
    fi
    popd > /dev/null
  fi

  # 2b. TVM Python patches (tvm 子模块)
  local tvm_patch="${patch_dir}/tvm_build_fixes.patch"
  if [[ -f "${tvm_patch}" ]]; then
    info "应用 TVM 编译修复补丁 (_ObjectSlotsMeta, LenientVerifyMemory, LowerTVMBuiltin)..."
    pushd "${MLC_SOURCE}/3rdparty/tvm" > /dev/null
    if git apply --check "${tvm_patch}" 2>/dev/null; then
      git apply "${tvm_patch}"
      ok "TVM 补丁已应用"
    else
      warn "TVM 补丁无法干净应用, 尝试 --3way..."
      git apply --3way "${tvm_patch}" 2>&1 || warn "部分 TVM 补丁可能需要手动解决冲突"
    fi
    popd > /dev/null
  fi

  # 2c. Android build.gradle patch
  local gradle_patch="${patch_dir}/android_build_gradle.patch"
  if [[ -f "${gradle_patch}" ]]; then
    info "应用 Gradle 补丁 (ONNX Runtime 依赖)..."
    pushd "${MLC_SOURCE}" > /dev/null
    if git apply --check "${gradle_patch}" 2>/dev/null; then
      git apply "${gradle_patch}"
      ok "Gradle 补丁已应用"
    else
      warn "Gradle 补丁可能已应用"
    fi
    popd > /dev/null
  fi

  ok "所有补丁已处理"
}

# -------------------- 3. 复制 Android 源码 --------------------
do_copy_android() {
  info "========== Step 3: 复制自定义 Android 源码 =========="

  local android_src="${SCRIPT_DIR}/android"
  local target_dir="${MLC_SOURCE}/android/MLCChat/app/src/main/java/ai/mlc/mlcchat"

  if [[ ! -d "${android_src}" ]]; then
    err "Android 源码目录不存在: ${android_src}"
    exit 1
  fi

  # VisionProcessor.kt — 新文件
  if [[ -f "${android_src}/VisionProcessor.kt" ]]; then
    cp "${android_src}/VisionProcessor.kt" "${target_dir}/"
    ok "已复制 VisionProcessor.kt"
  fi

  # AppViewModel.kt — 完整替换(包含 VLM 逻辑 + 性能日志 + max_tokens)
  if [[ -f "${android_src}/AppViewModel.kt" ]]; then
    cp "${android_src}/AppViewModel.kt" "${target_dir}/"
    ok "已复制 AppViewModel.kt"
  fi
}

# -------------------- 4. Python 环境 --------------------
do_python() {
  info "========== Step 4: 安装 Python 依赖 =========="

  # 检查 conda
  if ! command -v conda &>/dev/null; then
    err "conda 未找到, 请先安装 miniconda/mambaforge"
    exit 1
  fi

  # 创建/激活环境
  if ! conda env list | grep -q "^${CONDA_ENV} "; then
    info "创建 conda 环境: ${CONDA_ENV} (Python 3.12)..."
    conda create -n "${CONDA_ENV}" python=3.12 -y
  fi

  info "安装 nightly 包..."
  # 使用 conda run 确保在正确环境中
  conda run -n "${CONDA_ENV}" pip install \
    "mlc-ai-nightly-cpu==${MLC_AI_NIGHTLY_VER}" \
    "mlc-llm-nightly-cpu==${MLC_LLM_NIGHTLY_VER}" \
    "apache-tvm-ffi==${TVM_FFI_VER}" \
    "modelscope>=1.20.0" \
    2>&1 | tail -5

  # dev 模式安装 mlc-llm 源码 (覆盖 nightly 的 mlc_llm Python 包)
  info "Dev 模式安装 mlc-llm Python 包..."
  conda run -n "${CONDA_ENV}" pip install -e "${MLC_SOURCE}/python" --no-deps 2>&1 | tail -3

  ok "Python 环境就绪"
}

# -------------------- 5. 配置 libtvm 符号链接 --------------------
do_libtvm() {
  info "========== Step 5: 配置 libtvm 符号链接 =========="

  local tvm_build="${MLC_SOURCE}/3rdparty/tvm/build"
  mkdir -p "${tvm_build}"

  # 找到 nightly 包中的 libtvm
  local nightly_lib
  nightly_lib=$(conda run -n "${CONDA_ENV}" python -c "
import pathlib, tvm
print(pathlib.Path(tvm.__file__).parent / 'lib')
" 2>/dev/null)

  if [[ -z "${nightly_lib}" || ! -d "${nightly_lib}" ]]; then
    err "无法定位 nightly tvm 的 lib 目录"
    exit 1
  fi

  info "Nightly tvm lib: ${nightly_lib}"

  # 平台差异
  local lib_ext="dylib"
  [[ "${OS}" == "linux" ]] && lib_ext="so"
  [[ "${OS}" == "windows" ]] && lib_ext="dll"

  for lib_name in libtvm libtvm_runtime; do
    local src="${nightly_lib}/${lib_name}.${lib_ext}"
    local dst="${tvm_build}/${lib_name}.${lib_ext}"

    if [[ -f "${src}" ]]; then
      # 备份源码编译版本(如果存在且不是已有符号链接)
      if [[ -f "${dst}" && ! -L "${dst}" ]]; then
        mv "${dst}" "${dst}.bak"
        info "已备份: ${dst} → ${dst}.bak"
      fi
      ln -snf "${src}" "${dst}"
      ok "已链接: ${dst} → ${src}"
    else
      warn "未找到: ${src}"
    fi
  done

  ok "libtvm 链接配置完成"
}

# -------------------- 6. 验证 --------------------
do_verify() {
  info "========== 验证环境 =========="

  local ok_count=0
  local fail_count=0

  # 检查补丁
  if grep -q "PrecomputedEmbeddingDataNode" "${MLC_SOURCE}/cpp/serve/data.h" 2>/dev/null; then
    ok "C++ 补丁: PrecomputedEmbeddingData ✓"
    ((ok_count++))
  else
    err "C++ 补丁未应用"
    ((fail_count++))
  fi

  if grep -q "_patch_object_slots_meta" "${MLC_SOURCE}/3rdparty/tvm/python/tvm/__init__.py" 2>/dev/null; then
    ok "TVM 补丁: _ObjectSlotsMeta ✓"
    ((ok_count++))
  else
    err "TVM __init__.py 补丁未应用"
    ((fail_count++))
  fi

  if grep -q "LenientVerifyMemory" "${MLC_SOURCE}/3rdparty/tvm/python/tvm/s_tir/pipeline.py" 2>/dev/null; then
    ok "TVM 补丁: LenientVerifyMemory ✓"
    ((ok_count++))
  else
    err "TVM s_tir/pipeline.py 补丁未应用"
    ((fail_count++))
  fi

  if grep -q "LowerTVMBuiltin" "${MLC_SOURCE}/3rdparty/tvm/python/tvm/tirx/pipeline.py" 2>/dev/null; then
    ok "TVM 补丁: LowerTVMBuiltin ✓"
    ((ok_count++))
  else
    err "TVM tirx/pipeline.py 补丁未应用"
    ((fail_count++))
  fi

  if grep -q "onnxruntime-android" "${MLC_SOURCE}/android/MLCChat/app/build.gradle" 2>/dev/null; then
    ok "Gradle 补丁: ONNX Runtime ✓"
    ((ok_count++))
  else
    err "Gradle ONNX Runtime 补丁未应用"
    ((fail_count++))
  fi

  if [[ -f "${MLC_SOURCE}/android/MLCChat/app/src/main/java/ai/mlc/mlcchat/VisionProcessor.kt" ]]; then
    ok "Android: VisionProcessor.kt ✓"
    ((ok_count++))
  else
    err "VisionProcessor.kt 未复制"
    ((fail_count++))
  fi

  # 检查 libtvm 链接
  local tvm_build="${MLC_SOURCE}/3rdparty/tvm/build"
  local lib_ext="dylib"
  [[ "${OS}" == "linux" ]] && lib_ext="so"
  if [[ -L "${tvm_build}/libtvm.${lib_ext}" ]]; then
    ok "libtvm 符号链接 ✓"
    ((ok_count++))
  else
    warn "libtvm 链接未配置 (首次编译前需要)"
  fi

  echo ""
  info "验证结果: ${ok_count} 通过, ${fail_count} 失败"

  if [[ ${fail_count} -eq 0 ]]; then
    ok "环境配置完成! 下一步: bash compile_android_gpu.sh"
  else
    err "有 ${fail_count} 项未通过, 请检查上方日志"
  fi
}

# -------------------- 主逻辑 --------------------
ACTION="${1:-all}"

case "${ACTION}" in
  all)
    do_clone
    do_patch
    do_copy_android
    do_python
    do_libtvm
    do_verify
    ;;
  clone)
    do_clone
    ;;
  patch)
    do_patch
    do_copy_android
    ;;
  python)
    do_python
    ;;
  libtvm)
    do_libtvm
    ;;
  verify)
    do_verify
    ;;
  *)
    echo "用法: $0 [all|clone|patch|python|libtvm|verify]"
    echo ""
    echo "  all      完整设置 (默认)"
    echo "  clone    仅 clone mlc-llm"
    echo "  patch    仅应用补丁 + 复制 Android 源码"
    echo "  python   仅安装 Python 包"
    echo "  libtvm   仅配置 libtvm 链接"
    echo "  verify   仅验证环境"
    exit 0
    ;;
esac
