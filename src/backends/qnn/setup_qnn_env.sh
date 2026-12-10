#!/bin/bash
set -e

QAIRT_VERSION=2.53.0.261127
NDK_VERSION=r28c

apt-get update && \
apt-get install -y \
  ca-certificates curl unzip git build-essential cmake ninja-build \
  clang libc++1 libc++abi1 libc++-dev libc++abi-dev python3 python3-dev && \
apt-get clean && rm -rf /var/lib/apt/lists/*

# 1. QAIRT SDK 2.53.0.261127
curl -fL --retry 3 \
  "https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/${QAIRT_VERSION}/v${QAIRT_VERSION}.zip" \
  -o /tmp/qairt.zip && \
unzip -q -o /tmp/qairt.zip -d /opt && \
rm -f /tmp/qairt.zip

export QNN_SDK_ROOT="/opt/qairt/${QAIRT_VERSION}"
LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang" \
  "$QNN_SDK_ROOT/bin/x86_64-linux-clang/qnn-net-run" --help >/dev/null

# 2. Hexagon SDK 6.4.0.2
curl -fL --retry 3 \
  "https://softwarecenter.qualcomm.com/api/download/software/sdks/Hexagon_SDK/Linux/Debian/6.4.0.2/Hexagon_SDK_lnx.zip" \
  -o /tmp/Hexagon_SDK_lnx.zip && \
unzip -q -o /tmp/Hexagon_SDK_lnx.zip -d /opt && \
rm -f /tmp/Hexagon_SDK_lnx.zip

export HEXAGON_SDK_ROOT=/opt/Hexagon_SDK/6.4.0.2
"$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.04/Tools/bin/hexagon-clang++" --version

# 3. Android NDK r28c
curl -fL --retry 3 \
  "https://dl.google.com/android/repository/android-ndk-${NDK_VERSION}-linux.zip" \
  -o /tmp/ndk.zip && \
unzip -q -o /tmp/ndk.zip -d /opt && \
rm -f /tmp/ndk.zip

ls -la "/opt/android-ndk-${NDK_VERSION}/build/cmake/android.toolchain.cmake"
echo "[OK] QAIRT ${QAIRT_VERSION}, Hexagon SDK 6.4.0.2, Android NDK ${NDK_VERSION} installed."
