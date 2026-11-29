#!/usr/bin/env bash
# 一键编译 adm-dgxSpark release 二进制到 dist/。
#   ./build.sh                              # 编译宿主平台
#   ./build.sh aarch64-unknown-linux-gnu    # 指定 target（交叉编译）
#   SKIP_TYPECHECK=1 ./build.sh             # 跳过前端 typecheck
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

TARGET=""
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      sed -n '2,5p' "$0" 2>/dev/null || true
      exit 0
      ;;
    -*)
      echo "未知参数：$arg（-h 查看用法）" >&2
      exit 2
      ;;
    *)
      TARGET="$arg"
      ;;
  esac
done

VERSION=""
while IFS= read -r line; do
  case "$line" in
    'version = "'*)
      VERSION="${line#*\"}"
      VERSION="${VERSION%%\"*}"
      break
      ;;
  esac
done < Cargo.toml

if [ -n "$TARGET" ]; then
  HOST_TAG="$TARGET"
else
  HOST_TAG=""
  while IFS= read -r line; do
    case "$line" in
      host:*) HOST_TAG="${line#host: }" ;;
    esac
  done < <(rustc -vV)
fi

if [ "${SKIP_TYPECHECK:-0}" != "1" ] && command -v pnpm >/dev/null 2>&1 && [ -d node_modules ]; then
  echo ">>> pnpm typecheck"
  pnpm typecheck
fi

echo ">>> cargo build --release -p adm-cli（v${VERSION}，${HOST_TAG}）"
if [ -n "$TARGET" ]; then
  cargo build --release -p adm-cli --target "$TARGET"
  OUT_DIR="target/$TARGET/release"
else
  cargo build --release -p adm-cli
  OUT_DIR="target/release"
fi

case "$HOST_TAG" in
  *windows*) EXE=".exe" ;;
  *) EXE="" ;;
esac

BIN="$OUT_DIR/adm-dgxSpark$EXE"
if [ ! -f "$BIN" ]; then
  echo "!! 找不到编译产物：$BIN" >&2
  exit 1
fi

mkdir -p dist
OUT="dist/adm-dgxSpark${EXE}"
cp -f "$BIN" "$OUT"

if command -v wc >/dev/null 2>&1; then
  SIZE="$(wc -c < "$OUT" | tr -d ' ')"
  echo ">>> 完成：$OUT（$((SIZE / 1024 / 1024)) MB）"
else
  echo ">>> 完成：$OUT"
fi

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$OUT"
elif command -v shasum >/dev/null 2>&1; then
  shasum -a 256 "$OUT"
fi
