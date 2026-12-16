# 模型下载（使用当前 Hugging Face 配置）
# 用法: bash scripts/download_models.sh [0.5B|1.5B|3B|all]
set -e
PY=${PY:-python}
TARGET=${1:-0.5B}

download() {
  echo "== downloading $1 =="
  "$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$1'))"
}

case $TARGET in
  0.5B) download "Qwen/Qwen2.5-0.5B" ;;
  1.5B) download "Qwen/Qwen2.5-1.5B" ;;
  3B)   download "Qwen/Qwen2.5-3B" ;;
  7B)   download "Qwen/Qwen2.5-7B" ;;
  all)  download "Qwen/Qwen2.5-0.5B"; download "Qwen/Qwen2.5-1.5B" ;;
  *) echo "unknown target: $TARGET"; exit 1 ;;
esac
