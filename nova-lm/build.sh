#!/bin/bash
# Builds librime-nova-lm.dylib (arm64) into lib/rime-plugins/, next to the other Rime plugins.
# NOVA_LM_BACKEND=ane|dual|cpu; default: dual with Homebrew ggml, otherwise ane.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=..
BREW=$(brew --prefix)
GGML_PREFIX=$(brew --prefix ggml 2>/dev/null || true)
BACKEND=${NOVA_LM_BACKEND:-}
if [[ -z "$BACKEND" ]]; then
  if [[ -n "$GGML_PREFIX" && -f "$GGML_PREFIX/lib/libggml.dylib" ]]; then
    BACKEND=dual
  else
    BACKEND=ane
  fi
fi
case "$BACKEND" in
  ane|dual|cpu) ;;
  *) echo "NOVA_LM_BACKEND must be ane, dual, or cpu (got $BACKEND)" >&2; exit 1 ;;
esac

SOURCES=(nova_lm.cc)
DEFINES=(-DACCELERATE_NEW_LAPACK)
COMPILE_FLAGS=()
INCLUDES=(-I include -I "$ROOT/librime/src" -I "$ROOT/librime/include" -I "$BREW/include")
LIBS=("$ROOT/lib/librime.1.dylib")
FRAMEWORKS=(-framework Accelerate)

if [[ "$BACKEND" == ane || "$BACKEND" == dual ]]; then
  SOURCES+=(ane_tree_lm.mm)
  DEFINES+=(-DNOVA_LM_HAS_ANE)
  COMPILE_FLAGS+=(-fobjc-arc)
  FRAMEWORKS+=(-framework CoreML -framework Foundation)
fi
if [[ "$BACKEND" == ane ]]; then
  DEFINES+=(-DNOVA_LM_ANE_ONLY)
else
  if [[ -z "$GGML_PREFIX" || ! -f "$GGML_PREFIX/lib/libggml.dylib" ]]; then
    echo "NOVA_LM_BACKEND=$BACKEND needs Homebrew ggml (brew install ggml)" >&2
    exit 1
  fi
  INCLUDES+=(-I "$GGML_PREFIX/include")
  LIBS+=(-L "$GGML_PREFIX/lib" -lggml -lggml-base)
fi

clang++ -O3 -std=c++17 -arch arm64 -dynamiclib -fPIC ${COMPILE_FLAGS[@]+"${COMPILE_FLAGS[@]}"} \
  "${DEFINES[@]}" "${INCLUDES[@]}" \
  "${SOURCES[@]}" -o "$ROOT/lib/rime-plugins/librime-nova-lm.dylib" \
  -install_name @rpath/librime-nova-lm.dylib \
  "${LIBS[@]}" "${FRAMEWORKS[@]}"
echo "built $ROOT/lib/rime-plugins/librime-nova-lm.dylib ($BACKEND backend)"

if [[ "$BACKEND" != ane ]]; then
  # ggml picks its CPU/Metal backend at run time; the plugin looks for them in rime-plugins/nova-lm/.
  mkdir -p "$ROOT/lib/rime-plugins/nova-lm"
  cp "$GGML_PREFIX/libexec/"libggml-cpu-apple_m*.so "$ROOT/lib/rime-plugins/nova-lm/"
  if [ -f "$GGML_PREFIX/libexec/libggml-metal.so" ]; then
    cp "$GGML_PREFIX/libexec/libggml-metal.so" "$ROOT/lib/rime-plugins/nova-lm/"
  fi
  echo "copied ggml CPU/Metal backends to $ROOT/lib/rime-plugins/nova-lm/"
fi
