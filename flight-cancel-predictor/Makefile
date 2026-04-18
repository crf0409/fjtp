.PHONY: install train predict test clean

# 安装依赖
install:
	pip install -r requirements.txt

# 安装开发依赖
install-dev:
	pip install -r requirements.txt
	pip install pytest

# 训练模型
train:
	python -m flight_predictor.cli train

# 预测（需要指定 INPUT 参数）
predict:
	@if [ -z "$(INPUT)" ]; then \
		echo "用法: make predict INPUT=<csv文件路径> [OUTPUT=<输出路径>]"; \
	else \
		python -m flight_predictor.cli predict -i $(INPUT) $(if $(OUTPUT),-o $(OUTPUT),); \
	fi

# 运行测试
test:
	pytest tests/ -v

# 清理
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache
	rm -rf *.egg-info
	rm -rf dist build
