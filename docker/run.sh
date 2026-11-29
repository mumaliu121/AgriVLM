# 构建 & 运行脚本

#!/bin/bash
set -e

IMAGE="agrivlm:latest"

echo "═══════════════════════════════════════"
echo "  AgriVLM Docker 构建 & 运行"
echo "═══════════════════════════════════════"

# 1. 构建镜像
echo "▶ 构建 Docker 镜像..."
docker build -t "$IMAGE" .

# 2. 选择阶段
STAGE="${1:-serve}"
echo ""
echo "▶ 启动阶段: ${STAGE}"
case "${STAGE}" in
    data|stage0|stage1|stage2|stage3|stage4|all|serve|test)
        docker compose up -d "$STAGE"
        echo ""
        echo "容器已启动，查看日志："
        echo "  docker compose logs -f ${STAGE}"
        echo "进入容器："
        echo "  docker compose exec ${STAGE} bash"
        ;;
    *)
        echo "未知阶段: ${STAGE}"
        echo "可用阶段: data | stage0 | stage1 | stage2 | stage3 | stage4 | all | serve | test"
        echo ""
        echo "或直接启动完整服务："
        echo "  docker compose up -d api"
        echo "  docker compose up -d frontend"
        exit 1
        ;;
esac
