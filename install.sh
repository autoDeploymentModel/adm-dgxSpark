#!/usr/bin/env bash
# 一键安装 / 更新 adm-dgxSpark（仅支持 Ubuntu）
#   sudo ./install.sh
# 下载 GitHub 最新 release 二进制到 /usr/local/bin/adm（adm-dgxSpark 为兼容别名），
# 写入并启用 adm-dgxSpark.service（开机自启），启动后打印日志。
# 重复执行会自动比对版本：有新版则替换二进制并重启服务。
set -euo pipefail

REPO="autoDeploymentModel/adm-dgxSpark"
API_URL="https://api.github.com/repos/${REPO}/releases/latest"
RELEASES_URL="https://github.com/${REPO}/releases"
DOWNLOAD_BASE="https://github.com/${REPO}/releases/download"
SERVICE_NAME="adm-dgxSpark.service"
UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}"
DEST="/usr/local/bin/adm"
LEGACY_DEST="/usr/local/bin/adm-dgxSpark"
PORT=7788

log() { echo ">>> $*"; }
warn() { echo "!! $*" >&2; }
die() { echo "!! $*" >&2; exit 1; }

case "${1:-}" in
  -h|--help)
    sed -n '2,6p' "$0"
    exit 0
    ;;
  "") ;;
  *) die "未知参数：$1（-h 查看用法）" ;;
esac

# ---------- 平台检查 ----------
[ -r /etc/os-release ] || die "找不到 /etc/os-release，无法确认发行版"
# shellcheck disable=SC1091
. /etc/os-release
[ "${ID:-}" = "ubuntu" ] || die "仅支持 Ubuntu（当前：${PRETTY_NAME:-未知}）"

case "$(uname -m)" in
  aarch64|arm64)
    PLATFORM_TAG="aarch64"
    TARGET="aarch64-unknown-linux-gnu"
    ARCH_RE="aarch64|arm64"
    ;;
  *)
    die "不支持的架构：$(uname -m)（仅支持 aarch64 / arm64）"
    ;;
esac

command -v systemctl >/dev/null 2>&1 || die "未检测到 systemd（systemctl）"

# ---------- root 提权 ----------
if [ "$(id -u)" -ne 0 ]; then
  command -v sudo >/dev/null 2>&1 || die "需要 root 权限：sudo bash $0"
  log "需要 root 权限，自动通过 sudo 重新执行"
  exec sudo bash "$0" "$@"
fi

RUN_USER="${SUDO_USER:-root}"
if [ "$RUN_USER" != "root" ] && ! id "$RUN_USER" >/dev/null 2>&1; then
  warn "用户 ${RUN_USER} 不存在，服务改以 root 运行"
  RUN_USER="root"
fi
RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
[ -n "$RUN_HOME" ] || RUN_HOME="/root"
if [ "$RUN_USER" = "root" ]; then
  warn "服务将以 root 运行；建议用 docker 组内的普通用户执行：sudo ./install.sh"
fi

if ! command -v curl >/dev/null 2>&1; then
  log "未检测到 curl，使用 apt 安装"
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl
fi

# ---------- 解析最新 release ----------
TAG=""
ASSET_URL=""

fetch_release() {
  local resp asset
  resp="$(curl -fsSL --retry 3 --retry-delay 2 --connect-timeout 15 \
    -H 'Accept: application/vnd.github+json' \
    -H "User-Agent: adm-dgxSpark-install" \
    "$API_URL" 2>/dev/null || true)"
  [ -n "$resp" ] || return 0
  TAG="$(printf '%s\n' "$resp" \
    | grep -o '"tag_name":[[:space:]]*"[^"]*"' \
    | head -n 1 \
    | sed -E 's/.*"([^"]*)"$/\1/' || true)"
  asset="$(printf '%s\n' "$resp" \
    | grep -o 'https://[^"]*\.tar\.gz' \
    | grep -Ei "$ARCH_RE" \
    | grep -E -- '-linux\.tar\.gz$' \
    | head -n 1 || true)"
  if [ -z "$asset" ]; then
    asset="$(printf '%s\n' "$resp" \
      | grep -o 'https://[^"]*\.tar\.gz' \
      | grep -Ei "$ARCH_RE" \
      | head -n 1 || true)"
  fi
  if [ -z "$asset" ]; then
    TAG=""
  fi
  ASSET_URL="$asset"
}

fetch_release

if [ -z "$TAG" ] || [ -z "$ASSET_URL" ]; then
  log "GitHub API 不可用（限流或网络问题），改用 releases/latest 重定向解析"
  FINAL_URL="$(curl -fsSIL -o /dev/null -w '%{url_effective}' \
    "${RELEASES_URL}/latest" 2>/dev/null || true)"
  case "$FINAL_URL" in
    */tag/*) TAG="${FINAL_URL##*/tag/}" ;;
    *) TAG="" ;;
  esac
  [ -n "$TAG" ] || die "获取最新版本失败，请检查网络后重试，或手动访问 ${RELEASES_URL}"
  for name in \
    "adm-dgxSpark-${PLATFORM_TAG}-linux.tar.gz" \
    "adm-dgxSpark-linux-${PLATFORM_TAG}.tar.gz" \
    "adm-${TAG#v}-${TARGET}.tar.gz"; do
    url="${DOWNLOAD_BASE}/${TAG}/${name}"
    if curl -fsL -r 0-0 -o /dev/null "$url" 2>/dev/null; then
      ASSET_URL="$url"
      break
    fi
  done
  [ -n "$ASSET_URL" ] || die "版本 ${TAG} 没有适用于 ${PLATFORM_TAG} 的 tar.gz 产物：${RELEASES_URL}/tag/${TAG}"
fi

NEW_VER="${TAG#v}"
log "最新版本：${TAG}（${PLATFORM_TAG}）"
log "下载地址：${ASSET_URL}"

# ---------- 比对已安装版本 ----------
OLD_VER=""
if [ -x "$DEST" ]; then
  OLD_VER="$("$DEST" version 2>/dev/null | awk '{print $2}' || true)"
elif [ -x "$LEGACY_DEST" ] && [ ! -L "$LEGACY_DEST" ]; then
  # 兼容旧版本：旧安装把真实二进制放在 adm-dgxSpark，本次升级改为 adm + 软链
  OLD_VER="$("$LEGACY_DEST" version 2>/dev/null | awk '{print $2}' || true)"
fi
if [ -n "$OLD_VER" ]; then
  log "已安装版本：${OLD_VER}"
else
  log "未检测到已安装版本，执行全新安装"
fi

NEED_INSTALL=1
if [ -n "$OLD_VER" ]; then
  HIGHEST="$(printf '%s\n%s\n' "$OLD_VER" "$NEW_VER" | sort -V | tail -n 1)"
  if [ "$HIGHEST" = "$OLD_VER" ]; then
    NEED_INSTALL=0
  fi
fi

# ---------- 下载并安装二进制 ----------
if [ "$NEED_INSTALL" -eq 1 ]; then
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT

  CURL_PROGRESS="-sS"
  if [ -t 2 ]; then
    CURL_PROGRESS="--progress-bar"
  fi
  log "下载中…"
  curl -fL $CURL_PROGRESS --retry 3 --retry-delay 2 --connect-timeout 15 \
    -o "$TMP_DIR/pkg.tar.gz" "$ASSET_URL" \
    || die "下载失败，请检查网络后重试：${ASSET_URL}"

  mkdir -p "$TMP_DIR/x"
  tar -xzf "$TMP_DIR/pkg.tar.gz" -C "$TMP_DIR/x" \
    || die "解压失败（下载包可能不完整），请重试"
  BIN_SRC="$(find "$TMP_DIR/x" -type f \( -name 'adm-dgxSpark' -o -name 'adm' \) | head -n 1 || true)"
  if [ -z "$BIN_SRC" ]; then
    BIN_SRC="$(find "$TMP_DIR/x" -type f -perm -u+x | head -n 1 || true)"
  fi
  [ -n "$BIN_SRC" ] || die "压缩包内未找到可执行文件"

  mkdir -p "$(dirname "$DEST")"
  install -m 0755 "$BIN_SRC" "${DEST}.new"
  if [ -f "$DEST" ]; then
    cp -p "$DEST" "${DEST}.bak"
  fi
  mv -f "${DEST}.new" "$DEST"

  if ! "$DEST" version >/dev/null 2>&1; then
    if [ -f "${DEST}.bak" ]; then
      mv -f "${DEST}.bak" "$DEST"
      warn "新二进制无法运行，已回滚到旧版本"
    fi
    die "二进制校验失败（下载可能不完整），请重试"
  fi
  rm -f "${DEST}.bak"

  INSTALLED_VER="$("$DEST" version 2>/dev/null | awk '{print $2}' || true)"
  log "已安装：${DEST}（${INSTALLED_VER:-未知版本}）"
  if [ -n "$INSTALLED_VER" ] && [ "$INSTALLED_VER" != "$NEW_VER" ]; then
    warn "二进制自报版本 ${INSTALLED_VER} 与最新 tag ${TAG} 不一致（发布包可能滞后）"
  fi
else
  log "已是 ${NEW_VER}（最新），跳过下载"
fi

# 旧安装同版本跳过下载时：把真实文件 adm-dgxSpark 复制迁移为 adm
if [ ! -x "$DEST" ] && [ -x "$LEGACY_DEST" ] && [ ! -L "$LEGACY_DEST" ]; then
  log "迁移旧二进制：${LEGACY_DEST} -> ${DEST}"
  cp -f "$LEGACY_DEST" "$DEST"
fi
# 兼容旧命令名：真实文件为 adm，adm-dgxSpark 软链指向它
ln -sfn "$DEST" "$LEGACY_DEST"

# ---------- systemd 服务 ----------
cat > "${UNIT_PATH}.new" <<UNIT
[Unit]
Description=ADM-BE Web Console (adm-dgxSpark)
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Environment=HOME=${RUN_HOME}
Environment=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WorkingDirectory=${RUN_HOME}
ExecStart=${DEST} serve --host 0.0.0.0 --port ${PORT}
Restart=on-failure
RestartSec=3
KillMode=mixed
TimeoutStopSec=20

[Install]
WantedBy=multi-user.target
UNIT

UNIT_CHANGED=1
if [ -f "$UNIT_PATH" ] && cmp -s "${UNIT_PATH}.new" "$UNIT_PATH"; then
  UNIT_CHANGED=0
  rm -f "${UNIT_PATH}.new"
else
  mv -f "${UNIT_PATH}.new" "$UNIT_PATH"
fi
log "服务文件：${UNIT_PATH}（$([ "$UNIT_CHANGED" -eq 1 ] && echo 已更新 || echo 无变化)）"

if command -v docker >/dev/null 2>&1 && [ "$RUN_USER" != "root" ]; then
  if ! id -nG "$RUN_USER" | tr ' ' '\n' | grep -qx docker; then
    warn "用户 ${RUN_USER} 不在 docker 组，容器/模型功能将不可用：sudo usermod -aG docker ${RUN_USER}（重新登录后生效）"
  fi
fi
if [ -f /etc/systemd/system/adm.service ]; then
  warn "检测到旧服务 adm.service，若其占用 ${PORT} 端口请先停用：sudo systemctl disable --now adm"
fi

systemctl daemon-reload
systemctl enable "$SERVICE_NAME" >/dev/null 2>&1 || true

ACTIVE=0
if systemctl is-active --quiet "$SERVICE_NAME"; then
  ACTIVE=1
fi

if [ "$NEED_INSTALL" -eq 1 ] || [ "$UNIT_CHANGED" -eq 1 ] || [ "$ACTIVE" -eq 0 ]; then
  log "启动服务：${SERVICE_NAME}"
  systemctl restart "$SERVICE_NAME" || true
else
  log "服务已在运行且已是最新版本，跳过重启（手动重启：sudo systemctl restart ${SERVICE_NAME}）"
fi

for _ in $(seq 1 20); do
  if systemctl is-active --quiet "$SERVICE_NAME"; then
    break
  fi
  if systemctl is-failed --quiet "$SERVICE_NAME"; then
    break
  fi
  sleep 1
done

sleep 1
echo
log "服务状态：$(systemctl is-active "$SERVICE_NAME" 2>/dev/null || true)（开机自启已启用）"
echo "---------- journalctl -u ${SERVICE_NAME}（最近 60 行）----------"
journalctl -u "$SERVICE_NAME" -n 60 --no-pager 2>/dev/null || true
echo "---------------------------------------------------------------"

if ! systemctl is-active --quiet "$SERVICE_NAME"; then
  die "服务启动失败，请根据上方日志排查：journalctl -u ${SERVICE_NAME} -f"
fi

FINAL_VER="$("$DEST" version 2>/dev/null | awk '{print $2}' || true)"
IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
TOKEN_PATH="${RUN_HOME}/.local/share/com.adm.be/token"
echo
log "安装完成：${DEST}（${FINAL_VER:-$NEW_VER}）"
log "访问地址：http://${IP:-127.0.0.1}:${PORT}/"
log "访问 token：${TOKEN_PATH}（首次启动自动生成，查看：sudo cat ${TOKEN_PATH}）"
log "持续查看日志：journalctl -u ${SERVICE_NAME} -f"
