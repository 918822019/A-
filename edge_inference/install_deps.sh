#!/bin/bash
# ============================================================
# install_deps.sh — 安装基础工具依赖
#
# 支持 macOS / Linux (Ubuntu/Debian)
# 安装: conda, Android NDK r25, Rust, cmake, Java 17, git
#
# 用法:
#   bash install_deps.sh          # 安装全部
#   bash install_deps.sh conda    # 仅安装 conda
#   bash install_deps.sh ndk      # 仅安装 NDK
#   bash install_deps.sh rust     # 仅安装 Rust
#   bash install_deps.sh java     # 仅安装 Java 17
#   bash install_deps.sh cmake    # 仅安装 cmake
#   bash install_deps.sh check    # 仅检查已安装状态
# ============================================================
set -euo pipefail

info()  { echo -e "\033[1;34m[INFO]\033[0m $*"; }
ok()    { echo -e "\033[1;32m[OK]\033[0m $*"; }
warn()  { echo -e "\033[1;33m[WARN]\033[0m $*"; }
err()   { echo -e "\033[1;31m[ERROR]\033[0m $*" >&2; }

OS="unknown"
case "$(uname -s)" in
  Darwin) OS="macos" ;;
  Linux)  OS="linux" ;;
esac

ARCH="$(uname -m)"  # x86_64 / arm64 / aarch64

NDK_VERSION="25.2.9519653"
JAVA_VERSION="17"
CMDLINE_TOOLS_VERSION="11076708"  # Android cmdline-tools latest as of 2024

# -------------------- conda --------------------
install_conda() {
  if command -v conda &>/dev/null; then
    ok "conda 已安装: $(conda --version)"
    return
  fi

  info "安装 Miniconda..."
  local installer=""
  local url_base="https://repo.anaconda.com/miniconda"

  if [[ "${OS}" == "macos" ]]; then
    if [[ "${ARCH}" == "arm64" ]]; then
      installer="Miniconda3-latest-MacOSX-arm64.sh"
    else
      installer="Miniconda3-latest-MacOSX-x86_64.sh"
    fi
  elif [[ "${OS}" == "linux" ]]; then
    if [[ "${ARCH}" == "aarch64" ]]; then
      installer="Miniconda3-latest-Linux-aarch64.sh"
    else
      installer="Miniconda3-latest-Linux-x86_64.sh"
    fi
  fi

  curl -fsSL "${url_base}/${installer}" -o /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
  rm -f /tmp/miniconda.sh

  # 初始化 shell
  "$HOME/miniconda3/bin/conda" init "$(basename "$SHELL")"
  export PATH="$HOME/miniconda3/bin:$PATH"
  ok "Miniconda 已安装到 $HOME/miniconda3 (重启终端生效)"
}

# -------------------- Android NDK --------------------
install_ndk() {
  local sdk_root="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-$HOME/Library/Android/sdk}}"
  [[ "${OS}" == "linux" ]] && sdk_root="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-$HOME/Android/Sdk}}"
  local ndk_dir="${sdk_root}/ndk/${NDK_VERSION}"

  if [[ -d "${ndk_dir}" ]]; then
    ok "Android NDK r25 已安装: ${ndk_dir}"
    return
  fi

  info "安装 Android NDK r25..."
  mkdir -p "${sdk_root}"

  # 先安装 cmdline-tools (如果没有 sdkmanager)
  local sdkmanager=""
  if command -v sdkmanager &>/dev/null; then
    sdkmanager="sdkmanager"
  elif [[ -f "${sdk_root}/cmdline-tools/latest/bin/sdkmanager" ]]; then
    sdkmanager="${sdk_root}/cmdline-tools/latest/bin/sdkmanager"
  else
    info "下载 Android cmdline-tools..."
    local platform_tag="linux"
    [[ "${OS}" == "macos" ]] && platform_tag="mac"
    local tools_url="https://dl.google.com/android/repository/commandlinetools-${platform_tag}-${CMDLINE_TOOLS_VERSION}_latest.zip"
    curl -fsSL "${tools_url}" -o /tmp/cmdline-tools.zip
    mkdir -p "${sdk_root}/cmdline-tools"
    unzip -qo /tmp/cmdline-tools.zip -d "${sdk_root}/cmdline-tools/"
    mv "${sdk_root}/cmdline-tools/cmdline-tools" "${sdk_root}/cmdline-tools/latest" 2>/dev/null || true
    rm -f /tmp/cmdline-tools.zip
    sdkmanager="${sdk_root}/cmdline-tools/latest/bin/sdkmanager"
  fi

  # 接受许可
  yes | "${sdkmanager}" --sdk_root="${sdk_root}" --licenses &>/dev/null || true

  # 安装 NDK
  "${sdkmanager}" --sdk_root="${sdk_root}" "ndk;${NDK_VERSION}" "platform-tools"

  if [[ -d "${ndk_dir}" ]]; then
    ok "NDK r25 已安装: ${ndk_dir}"
  else
    err "NDK 安装失败, 请手动通过 Android Studio 安装"
  fi

  # 设置环境变量提示
  info "建议添加到 shell 配置:"
  echo "  export ANDROID_SDK_ROOT=\"${sdk_root}\""
  echo "  export ANDROID_NDK_HOME=\"${ndk_dir}\""
}

# -------------------- Rust --------------------
install_rust() {
  source "$HOME/.cargo/env" 2>/dev/null || true

  if command -v rustc &>/dev/null; then
    ok "Rust 已安装: $(rustc --version)"
    # 确保有 Android target
    if ! rustup target list --installed 2>/dev/null | grep -q aarch64-linux-android; then
      info "添加 aarch64-linux-android target..."
      rustup target add aarch64-linux-android
    fi
    ok "Rust aarch64-linux-android target ✓"
    return
  fi

  info "安装 Rust (stable)..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  source "$HOME/.cargo/env"
  rustup target add aarch64-linux-android
  ok "Rust 已安装: $(rustc --version)"
}

# -------------------- Java 17 --------------------
install_java() {
  # 检查是否已有 Java 17
  if java -version 2>&1 | grep -q "version \"17"; then
    ok "Java 17 已安装: $(java -version 2>&1 | head -1)"
    return
  fi

  # 检查常见安装路径
  local java17_home=""
  if [[ "${OS}" == "macos" ]]; then
    if [[ -d "/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home" ]]; then
      java17_home="/Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home"
    fi
  elif [[ "${OS}" == "linux" ]]; then
    for p in /usr/lib/jvm/java-17-openjdk-* /usr/lib/jvm/temurin-17-*; do
      [[ -d "$p" ]] && java17_home="$p" && break
    done
  fi

  if [[ -n "${java17_home}" ]]; then
    ok "Java 17 已安装 (未设为默认): ${java17_home}"
    info "添加到 shell 配置:  export JAVA_HOME=\"${java17_home}\""
    return
  fi

  info "安装 Java 17 (Eclipse Temurin)..."

  if [[ "${OS}" == "macos" ]]; then
    if command -v brew &>/dev/null; then
      brew install --cask temurin@17
    else
      err "需要 Homebrew 来安装 Java 17, 请先安装: /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
      return 1
    fi
  elif [[ "${OS}" == "linux" ]]; then
    if command -v apt-get &>/dev/null; then
      sudo apt-get update
      sudo apt-get install -y openjdk-17-jdk
    elif command -v yum &>/dev/null; then
      sudo yum install -y java-17-openjdk-devel
    elif command -v dnf &>/dev/null; then
      sudo dnf install -y java-17-openjdk-devel
    else
      err "未识别的包管理器, 请手动安装 Java 17"
      return 1
    fi
  fi

  ok "Java 17 安装完成"
}

# -------------------- cmake --------------------
install_cmake() {
  if command -v cmake &>/dev/null; then
    local ver
    ver=$(cmake --version | head -1 | awk '{print $3}')
    ok "cmake 已安装: ${ver}"
    return
  fi

  info "安装 cmake..."

  if [[ "${OS}" == "macos" ]]; then
    if command -v brew &>/dev/null; then
      brew install cmake
    else
      err "需要 Homebrew, 请先安装 Homebrew"
      return 1
    fi
  elif [[ "${OS}" == "linux" ]]; then
    if command -v apt-get &>/dev/null; then
      sudo apt-get update
      sudo apt-get install -y cmake
      # 检查版本是否 >= 3.24
      local ver
      ver=$(cmake --version | head -1 | awk '{print $3}')
      local major minor
      major=$(echo "$ver" | cut -d. -f1)
      minor=$(echo "$ver" | cut -d. -f2)
      if [[ "$major" -lt 3 || ("$major" -eq 3 && "$minor" -lt 24) ]]; then
        warn "cmake ${ver} 版本过低 (需要 >=3.24), 通过 pip 安装新版..."
        pip install cmake --upgrade
      fi
    elif command -v yum &>/dev/null || command -v dnf &>/dev/null; then
      pip install cmake
    fi
  fi

  ok "cmake 安装完成: $(cmake --version | head -1)"
}

# -------------------- git --------------------
install_git() {
  if command -v git &>/dev/null; then
    ok "git 已安装: $(git --version)"
    return
  fi

  info "安装 git..."
  if [[ "${OS}" == "macos" ]]; then
    xcode-select --install 2>/dev/null || brew install git
  elif [[ "${OS}" == "linux" ]]; then
    if command -v apt-get &>/dev/null; then
      sudo apt-get update && sudo apt-get install -y git
    elif command -v yum &>/dev/null; then
      sudo yum install -y git
    fi
  fi
  ok "git 已安装"
}

# -------------------- 状态检查 --------------------
do_check() {
  echo ""
  info "========== 依赖检查 =========="
  local pass=0 fail=0

  # conda
  if command -v conda &>/dev/null; then
    ok "conda: $(conda --version)"; ((pass++))
  else
    err "conda: 未安装"; ((fail++))
  fi

  # NDK
  local sdk_root="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-$HOME/Library/Android/sdk}}"
  [[ "${OS}" == "linux" ]] && sdk_root="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-$HOME/Android/Sdk}}"
  if [[ -d "${sdk_root}/ndk/${NDK_VERSION}" ]]; then
    ok "NDK r25: ${sdk_root}/ndk/${NDK_VERSION}"; ((pass++))
  else
    err "NDK r25: 未找到"; ((fail++))
  fi

  # Rust
  source "$HOME/.cargo/env" 2>/dev/null || true
  if command -v rustc &>/dev/null; then
    ok "Rust: $(rustc --version | awk '{print $2}')"
    if rustup target list --installed 2>/dev/null | grep -q aarch64-linux-android; then
      ok "Rust target: aarch64-linux-android ✓"; ((pass++))
    else
      err "Rust target: aarch64-linux-android 未安装"; ((fail++))
    fi
    ((pass++))
  else
    err "Rust: 未安装"; ((fail++))
  fi

  # cmake
  if command -v cmake &>/dev/null; then
    ok "cmake: $(cmake --version | head -1 | awk '{print $3}')"; ((pass++))
  else
    err "cmake: 未安装"; ((fail++))
  fi

  # Java
  if java -version 2>&1 | grep -q 'version "17'; then
    ok "Java 17: $(java -version 2>&1 | head -1)"; ((pass++))
  else
    local found=false
    for jh in /Library/Java/JavaVirtualMachines/temurin-17.jdk/Contents/Home /usr/lib/jvm/java-17-openjdk-*; do
      if [[ -d "$jh" ]]; then
        warn "Java 17 已安装但非默认 JAVA_HOME: $jh"; found=true; ((pass++)); break
      fi
    done
    if ! $found; then
      err "Java 17: 未安装"; ((fail++))
    fi
  fi

  # git
  if command -v git &>/dev/null; then
    ok "git: $(git --version | awk '{print $3}')"; ((pass++))
  else
    err "git: 未安装"; ((fail++))
  fi

  echo ""
  info "结果: ${pass} 已安装, ${fail} 缺失"
  [[ ${fail} -eq 0 ]] && ok "所有依赖就绪! 下一步: bash setup.sh"
  return ${fail}
}

# -------------------- 主逻辑 --------------------
ACTION="${1:-all}"

case "${ACTION}" in
  all)
    info "========== 安装全部基础依赖 (${OS} ${ARCH}) =========="
    echo ""
    install_git
    install_conda
    install_rust
    install_cmake
    install_java
    install_ndk
    echo ""
    do_check
    ;;
  conda)   install_conda ;;
  ndk)     install_ndk ;;
  rust)    install_rust ;;
  java)    install_java ;;
  cmake)   install_cmake ;;
  git)     install_git ;;
  check)   do_check ;;
  *)
    echo "用法: $0 [all|conda|ndk|rust|java|cmake|git|check]"
    exit 0
    ;;
esac
