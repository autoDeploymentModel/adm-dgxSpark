#!/usr/bin/env bash
# 构建 DeepSeek-V4.1-Flash-1214 双机 TensorFold（EXL3 mul1 · TP=2 · sm_121）推理引擎镜像。
#
# 合同（doc/deepseek-v41-flash-1214-dual-node-deploy-plan.md §3.1 / §3.4）：
#   - 可重复执行；克隆/复用上游 pin commit（默认 tag v1.4.5，含补丁 0001–0110，修复 0080 主机程序缓存泄漏 /
#     0079 多流 CUDA 竞态 / 0094 会话恢复 fail-fast 等），以上游 zig/Dockerfile +
#     zig/patches-upstream/ 为构建上下文执行 docker build（--build-arg BASE_IMAGE/TF_REPO/TF_REF/
#     ZIG_VERSION/ZIG_SHA256/ZIG_MIRRORS/IMAGE_HASH）。
#   - 默认只在**本机**产出镜像 `tensorfold-dsv41:dsv41-mul1-tp2-<hash12>`，不依赖 registry、不推送。
#   - --tag 覆盖 tag；--base 覆盖基础镜像；--save 导出 <basename>.tar.gz + .sha256；
#     --push 推送到 registry（需配合 --tag 指向 registry 仓库）。
#   - 构建后校验镜像 LABEL tf.hash == hash12，并断言镜像内二进制 / libtfgrammar.so /
#     tp_mailbox.fatbin 齐全。
#
# 环境变量（可选）：
#   DSV41_UPSTREAM_REPO  上游配方仓库（默认 https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git）
#   DSV41_UPSTREAM_REF   上游 pin ref（默认 v1.4.5）
#   DSV41_UPSTREAM_DIR   上游源码缓存目录（默认 $HOME/.cache/adm-dsv41-upstream）
#   DOCKER_PLATFORM      构建平台（默认 linux/arm64）
#   DSV41_BUILD_NETWORK  docker build 的 --network（Linux 默认 host，便于 RUN 访问宿主机 127.0.0.1 代理；置空关闭）
#   HTTP_PROXY / HTTPS_PROXY / NO_PROXY / ALL_PROXY（大小写均可）：若已导出则作为 --build-arg 传给 RUN 步骤
set -euo pipefail
export LC_ALL=C

UPSTREAM_REPO="${DSV41_UPSTREAM_REPO:-https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git}"
UPSTREAM_REF="${DSV41_UPSTREAM_REF:-v1.4.5}"
UPSTREAM_DIR="${DSV41_UPSTREAM_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/adm-dsv41-upstream}"
DOCKER_PLATFORM="${DOCKER_PLATFORM:-linux/arm64}"
if [ "${DSV41_BUILD_NETWORK+x}" = "x" ]; then
  BUILD_NETWORK="$DSV41_BUILD_NETWORK"
elif [ "$(uname -s 2>/dev/null || true)" = "Linux" ]; then
  BUILD_NETWORK="host"
else
  BUILD_NETWORK=""
fi

TF_REPO="https://github.com/ashhart/TensorFold.git"
TF_REF="83b5b7f186570f74066f31454b43f499d54a8628"
ZIG_VERSION="0.17.0"
ZIG_SHA256="9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8"
ZIG_MIRRORS="https://zig.linus.dev/zig"
BASE_IMAGE="nvcr.io/nvidia/pytorch:26.07-py3"
TAG=""
DO_SAVE=0
DO_PUSH=0

die() { printf '[build-image] ERROR: %s\n' "$*" >&2; exit 1; }
log() { printf '[build-image] %s\n' "$*"; }
validate_proxy_url() {
  local name="$1" val="$2"
  case "$val" in
    http://*|https://*|socks5://*|socks5h://*) ;;
    *) die "代理环境变量 $name=$val 格式非法：必须带协议，例如 http://127.0.0.1:7890" ;;
  esac
  case "${val#*://}" in
    ""|*"://"*) die "代理环境变量 $name=$val 格式非法（主机与端口之间不要写 '//'，端口应写成 :<端口>，例如 http://127.0.0.1:1080）" ;;
  esac
}
usage() {
  cat <<'EOF'
用法: ./scripts/docker/dsv41-tensorfold/build-image.sh [选项]

选项:
  --tag <image:tag>   覆盖镜像 tag（默认 tensorfold-dsv41:dsv41-mul1-tp2-<hash12>）
  --base <image>      覆盖基础镜像（默认 nvcr.io/nvidia/pytorch:26.07-py3；换镜像源前缀会改变 hash12）
  --save              导出到当前目录 <tag>.tar.gz + .sha256（可用 SAVE_DIR 指定目录）
  --push              构建校验通过后 docker push <tag>（需 --tag 指向 registry 仓库）
  -h, --help          显示本帮助

说明:
  - 默认只在本地构建，不推不拉远程 registry；镜像随后由 tensorfold_prepare 同步到 worker。
  - 需要 Docker daemon 可用；linux/arm64 建议在 head（DGX Spark）直接构建。
  - x86 宿主可用 `docker run --privileged --rm tonistiigi/binfmt --install arm64` 启用 QEMU 模拟
    （慢数小时，仅作备选），或带 --save 导出后拷到 head 执行 `gunzip -c <archive>.tar.gz | docker load`。
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --tag) [ $# -ge 2 ] || die "--tag 需要参数"; TAG="$2"; shift 2 ;;
    --tag=*) TAG="${1#--tag=}"; shift ;;
    --base) [ $# -ge 2 ] || die "--base 需要参数"; BASE_IMAGE="$2"; shift 2 ;;
    --base=*) BASE_IMAGE="${1#--base=}"; shift ;;
    --save) DO_SAVE=1; shift ;;
    --push) DO_PUSH=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "未知参数: $1（--help 查看用法）" ;;
  esac
done

command -v docker >/dev/null 2>&1 || die "未找到 docker CLI（请先安装 Docker）"
command -v git >/dev/null 2>&1 || die "未找到 git CLI"
command -v sha256sum >/dev/null 2>&1 || die "未找到 sha256sum"
docker info >/dev/null 2>&1 || die "Docker daemon 不可用（请先启动 Docker 服务 / 检查 docker 权限）"

# 1) 克隆/复用上游 pin commit
if [ ! -d "$UPSTREAM_DIR/.git" ]; then
  log "克隆上游配方 $UPSTREAM_REPO @ $UPSTREAM_REF → $UPSTREAM_DIR"
  mkdir -p "$(dirname "$UPSTREAM_DIR")"
  git init -q "$UPSTREAM_DIR"
  git -C "$UPSTREAM_DIR" remote add origin "$UPSTREAM_REPO"
fi
if ! git -C "$UPSTREAM_DIR" rev-parse -q --verify "${UPSTREAM_REF}^{commit}" >/dev/null 2>&1; then
  log "拉取上游 ref: $UPSTREAM_REF"
  # 显式 refspec 把 tag 落到本地 refs/tags/；旧写法只写 FETCH_HEAD，后续 checkout "${UPSTREAM_REF}^{commit}" 会失败
  if ! git -C "$UPSTREAM_DIR" fetch -q --depth 1 origin "refs/tags/${UPSTREAM_REF}:refs/tags/${UPSTREAM_REF}" 2>/dev/null; then
    git -C "$UPSTREAM_DIR" fetch -q --depth 1 origin "$UPSTREAM_REF" \
      || die "拉取上游仓库失败（$UPSTREAM_REPO @ $UPSTREAM_REF）；检查网络/代理"
    # 非 tag ref（分支 / commit）浅拉取只落 FETCH_HEAD：固定为本地 tag，便于下次复用
    if ! git -C "$UPSTREAM_DIR" rev-parse -q --verify "${UPSTREAM_REF}^{commit}" >/dev/null 2>&1; then
      git -C "$UPSTREAM_DIR" update-ref "refs/tags/${UPSTREAM_REF}" FETCH_HEAD
    fi
  fi
fi
git -C "$UPSTREAM_DIR" rev-parse -q --verify "${UPSTREAM_REF}^{commit}" >/dev/null 2>&1 \
  || die "无法解析上游 ref: $UPSTREAM_REF（$UPSTREAM_DIR）"
git -C "$UPSTREAM_DIR" checkout -q --detach "${UPSTREAM_REF}^{commit}" || die "检出上游 $UPSTREAM_REF 失败"
[ -f "$UPSTREAM_DIR/zig/Dockerfile" ] || die "上游仓库缺少 zig/Dockerfile（$UPSTREAM_DIR）"
[ -d "$UPSTREAM_DIR/zig/patches-upstream" ] || die "上游仓库缺少 zig/patches-upstream（$UPSTREAM_DIR）"
log "上游源码已就绪: $(git -C "$UPSTREAM_DIR" rev-parse HEAD)（$(ls "$UPSTREAM_DIR"/zig/patches-upstream/*.patch | wc -l) 个上游补丁）"

# 2) hash12 = sha256(patches-upstream/*.patch + zig/Dockerfile + "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE") 前 12 位
HASH=$( ( cd "$UPSTREAM_DIR" && cat zig/patches-upstream/*.patch 2>/dev/null; cat zig/Dockerfile; echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE" ) | sha256sum | cut -c1-12 )
[ -n "$HASH" ] || die "计算 hash12 失败"
if [ -z "$TAG" ]; then
  TAG="tensorfold-dsv41:dsv41-mul1-tp2-$HASH"
fi
log "镜像: $TAG（hash12=$HASH，base=$BASE_IMAGE，platform=$DOCKER_PLATFORM）"

# 3) 构建上下文：zig/Dockerfile + zig/patches-upstream/
CTX=$(mktemp -d "${TMPDIR:-/tmp}/adm-dsv41-build.XXXXXX")
trap 'rm -rf -- "$CTX"' EXIT
cp "$UPSTREAM_DIR/zig/Dockerfile" "$CTX/Dockerfile"
mkdir -p "$CTX/patches-upstream"
cp -r "$UPSTREAM_DIR/zig/patches-upstream/." "$CTX/patches-upstream/"

BUILD_ARGS=(
  --build-arg "BASE_IMAGE=$BASE_IMAGE"
  --build-arg "TF_REPO=$TF_REPO"
  --build-arg "TF_REF=$TF_REF"
  --build-arg "ZIG_VERSION=$ZIG_VERSION"
  --build-arg "ZIG_SHA256=$ZIG_SHA256"
  --build-arg "ZIG_MIRRORS=$ZIG_MIRRORS"
  --build-arg "IMAGE_HASH=$HASH"
)
PROXY_ARGS=()
for pv in HTTP_PROXY HTTPS_PROXY FTP_PROXY NO_PROXY ALL_PROXY http_proxy https_proxy ftp_proxy no_proxy all_proxy; do
  val="${!pv:-}"
  [ -z "$val" ] || {
    case "$pv" in
      [Nn][Oo]_[Pp][Rr][Oo][Xx][Yy]) ;;
      *) validate_proxy_url "$pv" "$val" ;;
    esac
    BUILD_ARGS+=(--build-arg "$pv=$val"); PROXY_ARGS+=("$pv");
  }
done
NETWORK_ARGS=()
[ -z "$BUILD_NETWORK" ] || NETWORK_ARGS+=(--network "$BUILD_NETWORK")
[ ${#PROXY_ARGS[@]} -eq 0 ] || log "已转发代理构建参数: ${PROXY_ARGS[*]}（Docker RUN 通过代理访问 GitHub/apt 等）"

log "开始 docker build（首次构建约 25 GB，需访问 nvcr.io / apt / Zig 源 / GitHub / libjpeg / libwebp 网络；network=${BUILD_NETWORK:-default}）..."
docker build \
  --platform "$DOCKER_PLATFORM" \
  -t "$TAG" \
  -f "$CTX/Dockerfile" \
  "${NETWORK_ARGS[@]}" \
  "${BUILD_ARGS[@]}" \
  "$CTX" || die "docker build 失败（检查 daemon 网络 / 代理 / --base 是否可达；GitHub 连接被重置时请 export HTTP_PROXY/HTTPS_PROXY 或小写版本后重跑）"

# 4) 构建后校验：LABEL tf.hash + 镜像内文件齐全
LABEL_HASH=$(docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$TAG" 2>/dev/null || true)
[ "$LABEL_HASH" = "$HASH" ] || die "镜像 LABEL tf.hash 校验失败：期望 $HASH，实际 '$LABEL_HASH'"
log "LABEL tf.hash 校验通过: $LABEL_HASH"

docker run --rm --platform "$DOCKER_PLATFORM" --entrypoint sh "$TAG" -c '
  set -e
  for f in tensorfold-dsv41 tf-dsv41 tf-dsv41-token-map tf-dsv41-assets tf-dsv41-engram-pack; do
    test -x "/opt/tensorfold/bin/$f" || { echo "missing binary: /opt/tensorfold/bin/$f" >&2; exit 1; }
  done
  test -f /opt/tensorfold/lib/libtfgrammar.so || { echo "missing lib: /opt/tensorfold/lib/libtfgrammar.so" >&2; exit 1; }
  test -f /opt/tensorfold/share/tp_mailbox.fatbin || { echo "missing kernel: /opt/tensorfold/share/tp_mailbox.fatbin" >&2; exit 1; }
  echo IMAGE_FILES_OK
' >/dev/null || die "镜像内文件断言失败（/opt/tensorfold/bin/*、libtfgrammar.so、tp_mailbox.fatbin）"
log "镜像内二进制 / libtfgrammar.so / tp_mailbox.fatbin 断言通过"

# 5) 可选：--save / --push
if [ "$DO_SAVE" -eq 1 ]; then
  SAVE_DIR="${SAVE_DIR:-$PWD}"
  mkdir -p "$SAVE_DIR"
  BASE_NAME=$(printf '%s' "$TAG" | tr '/:' '__')
  OUT="$SAVE_DIR/${BASE_NAME}.tar.gz"
  log "导出镜像到 $OUT ..."
  docker save "$TAG" | gzip -c > "$OUT"
  sha256sum "$OUT" > "$OUT.sha256"
  log "导出完成: $OUT（校验文件 $OUT.sha256）"
fi
if [ "$DO_PUSH" -eq 1 ]; then
  log "推送镜像 $TAG ..."
  docker push "$TAG" || die "docker push 失败（--tag 是否指向可推送的 registry 仓库？）"
fi

log "全部完成: $TAG"
