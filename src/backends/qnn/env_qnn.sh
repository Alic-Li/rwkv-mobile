#!/bin/bash

export QAIRT_VERSION=2.53.0.261127
export QNN_SDK_ROOT="/opt/qairt/${QAIRT_VERSION}"
export QAIRT_SDK_ROOT="$QNN_SDK_ROOT"
export HEXAGON_SDK_ROOT="/opt/Hexagon_SDK/6.4.0.2"
export ANDROID_NDK_ROOT="/opt/android-ndk-r28c"
export ANDROID_NDK_HOME="$ANDROID_NDK_ROOT"

source "$QNN_SDK_ROOT/bin/envsetup.sh"

export PATH="$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.04/Tools/bin:$PATH"

echo "QNN_SDK_ROOT=$QNN_SDK_ROOT"
echo "HEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT"
echo "ANDROID_NDK_ROOT=$ANDROID_NDK_ROOT"
