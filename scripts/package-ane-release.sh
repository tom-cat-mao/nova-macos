#!/bin/bash
# 基于现有 NovaSquirrel.app（或 build-release 产物）打纯 Apple Silicon ANE 版安装包：
# - 仅编纯 ANE 插件（NOVA_LM_BACKEND=ane，彻底移除 libggml / libomp / CPU 后端 .so）
# - 放入预编译多函数 CoreML 模型（gpt2_ane.mlmodelc + gpt2_ane_aux.bin），移除 gpt2.gguf
# - 产出 build-release/Nova-<版本>-ane.pkg 与 build-release/SHA256SUMS
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE_APP="${NOVA_BASE_APP:-$ROOT/build-release/Build/Products/Release/Squirrel.app}"
LM="${NOVA_LM_DIR:-$ROOT/nova-lm/model}"
OUT="${NOVA_OUT_DIR:-$ROOT/build-release}"
STAGE="$OUT/pkgroot"
PKGDIR="$ROOT/package/nova"

[ -d "$BASE_APP" ] || { echo "找不到构建产物（先运行 scripts/build-nova.sh，或设置 NOVA_BASE_APP）: $BASE_APP" >&2; exit 1; }
[ -d "$LM/gpt2_ane.mlmodelc" ] && [ -f "$LM/gpt2_ane_aux.bin" ] || {
  echo "缺少 ANE 模型，请先运行 nova-lm/tools/gguf_to_coreml.py 生成 $LM/gpt2_ane.mlmodelc 和 gpt2_ane_aux.bin" >&2
  exit 1
}

# 1. 使用基准 App 的 librime.1.dylib 编译纯 ANE 插件
mkdir -p "$ROOT/lib/rime-plugins"
if [ -n "${NOVA_BASE_APP:-}" ] || [ ! -f "$ROOT/lib/librime.1.dylib" ]; then
  cp "$BASE_APP/Contents/Frameworks/librime.1.dylib" "$ROOT/lib/librime.1.dylib"
fi
NOVA_LM_BACKEND=ane bash "$ROOT/nova-lm/build.sh"

# 2. 组装纯 ANE 版 NovaSquirrel.app
rm -rf "$STAGE" "$OUT/nova-component.pkg" "$OUT/distribution.xml"
mkdir -p "$STAGE"
ditto --noqtn "$BASE_APP" "$STAGE/NovaSquirrel.app"

APP="$STAGE/NovaSquirrel.app"
FW="$APP/Contents/Frameworks"
SS="$APP/Contents/SharedSupport"

# 移除旧 ggml / libomp / CPU 后端与 gguf 模型
rm -f "$FW"/libggml*.dylib "$FW/libomp.dylib" "$SS/nova_lm/gpt2.gguf"
rm -rf "$FW/rime-plugins/nova-lm" "$SS/nova_lm/gpt2_ane.mlmodelc" "$SS/nova_lm/gpt2_ane_aux.bin"

# 放入纯 ANE 插件并修正 rpath
cp "$ROOT/lib/rime-plugins/librime-nova-lm.dylib" "$FW/rime-plugins/librime-nova-lm.dylib"
chmod u+w "$FW/rime-plugins/librime-nova-lm.dylib"
install_name_tool -add_rpath @loader_path/.. "$FW/rime-plugins/librime-nova-lm.dylib" 2>/dev/null || true
if otool -L "$FW/rime-plugins/librime-nova-lm.dylib" | grep -q /opt/homebrew; then
  echo "纯 ANE 插件仍引用 /opt/homebrew" >&2
  exit 1
fi

# 放入 ANE 模型与最新 nova.schema.yaml
cp -R "$LM/gpt2_ane.mlmodelc" "$SS/nova_lm/"
cp "$LM/gpt2_ane_aux.bin" "$SS/nova_lm/"
cp "$ROOT/nova-schema/nova.schema.yaml" "$SS/nova.schema.yaml"

# 清理扩展属性并重新签名
xattr -rd com.apple.provenance "$APP" 2>/dev/null || true
xattr -rd com.apple.macl "$APP" 2>/dev/null || true

IDENTITY="${NOVA_SIGN_IDENTITY:-$(security find-identity -v -p codesigning 2>/dev/null \
  | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -1 || true)}"

if [ -n "$IDENTITY" ]; then
  SIGN_ARGS=(--force --timestamp --options runtime --sign "$IDENTITY")
else
  SIGN_ARGS=(--force --sign -)
fi

for f in "$FW"/rime-plugins/*.dylib "$FW"/*.dylib \
         "$APP"/Contents/MacOS/rime-install "$APP"/Contents/MacOS/rime_dict_manager "$APP"/Contents/MacOS/rime_deployer; do
  [ -f "$f" ] && codesign "${SIGN_ARGS[@]}" "$f"
done
[ -d "$APP/Contents/Helpers/NovaGuide.app" ] && codesign "${SIGN_ARGS[@]}" "$APP/Contents/Helpers/NovaGuide.app"
[ -d "$APP/Contents/Helpers/NovaPlugins.app" ] && codesign "${SIGN_ARGS[@]}" "$APP/Contents/Helpers/NovaPlugins.app"
codesign "${SIGN_ARGS[@]}" --entitlements "$ROOT/resources/Squirrel.entitlements" "$APP"
codesign --verify --deep --strict "$APP"

# 3. 打包 .pkg 与 SHA256SUMS
BASE_VER=$(/usr/libexec/PlistBuddy -c "Print CFBundleVersion" "$APP/Contents/Info.plist")
VERSION="${NOVA_RELEASE_VERSION:-${BASE_VER}-ane}"
chmod 755 "$PKGDIR/scripts/preinstall" "$PKGDIR/scripts/postinstall"

pkgbuild \
  --root "$STAGE" \
  --component-plist "$PKGDIR/component.plist" \
  --identifier im.nova.inputmethod.NovaSquirrel \
  --version "$BASE_VER" \
  --install-location "/Library/Input Methods" \
  --scripts "$PKGDIR/scripts" \
  --compression latest --min-os-version 15.0 \
  "$OUT/nova-component.pkg"

sed "s/VERSION/$VERSION/" "$PKGDIR/distribution.xml" > "$OUT/distribution.xml"
INST_IDENTITY="${NOVA_INSTALLER_IDENTITY:-$(security find-identity -v 2>/dev/null \
  | sed -n 's/.*"\(Developer ID Installer: [^"]*\)".*/\1/p' | head -1 || true)}"
PKG="$OUT/Nova-${VERSION}.pkg"
INST_SIGN=()
if [ -n "$INST_IDENTITY" ]; then
  INST_SIGN=(--sign "$INST_IDENTITY" --timestamp)
else
  echo "没有 Developer ID Installer 证书，安装包不签名。"
fi
productbuild --distribution "$OUT/distribution.xml" --resources "$PKGDIR/resources" --package-path "$OUT" ${INST_SIGN[@]+"${INST_SIGN[@]}"} "$PKG"
rm -rf "$STAGE" "$OUT/nova-component.pkg" "$OUT/distribution.xml"

(cd "$OUT" && shasum -a 256 "$(basename "$PKG")" > SHA256SUMS)
echo "纯 ANE 安装包：${PKG}（$(du -h "$PKG" | cut -f1)）"
echo "校验文件：${OUT}/SHA256SUMS"
