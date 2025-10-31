# ============================================================
# Telco Churn MLOps Project - Makefile
# ============================================================

# Python Interpreter
PYTHON = python

# Paths
TRAIN_SCRIPT = src/trainmodel.py
EVAL_SCRIPT  = src/evaluatemodel.py
TEST_SCRIPT  = src/testmodel.py
API_SCRIPT   = src/app/main.py
MODEL_DIR    = model
MODEL_PATH   = $(MODEL_DIR)/histgradientboosting_model.pkl

# Docker Config
IMAGE_NAME = telco-churn-api
TAG = latest
CONTAINER_NAME = telco_container
PORT = 8000

# ============================================================
# 🧹 Code Quality & Formatting
# ============================================================
lint:
	@echo "🔎 Running pylint..."
	pylint $(TRAIN_SCRIPT) $(EVAL_SCRIPT) $(TEST_SCRIPT) $(API_SCRIPT)

flake:
	@echo "🔎 Running flake8..."
	flake8 src

type-check:
	@echo "🔎 Running mypy..."
	mypy src

check-quality: lint flake type-check

format:
	@echo "🎨 Formatting code with black..."
	black src

# ============================================================
# 🧠 Data & Model Pipeline
# ============================================================
prepare:
	@echo "📦 Preparing data..."
	$(PYTHON) $(TRAIN_SCRIPT)

train:
	@echo "🤖 Training model..."
	$(PYTHON) $(TRAIN_SCRIPT)

evaluate:
	@echo "📊 Evaluating model..."
	$(PYTHON) $(EVAL_SCRIPT)

test:
	@echo "🧪 Testing model on sample data..."
	$(PYTHON) $(TEST_SCRIPT)

# ============================================================
# 🚀 FastAPI Server Commands
# ============================================================
run-api:
	@echo "🌐 Starting FastAPI server..."
	cd src/app && uvicorn main:app --reload --host 0.0.0.0 --port $(PORT)

# ============================================================
# 🐳 Docker Tasks
# ============================================================
docker-build:
	@echo "🐳 Building Docker image..."
	docker build -t $(IMAGE_NAME):$(TAG) .

docker-run:
	@echo "▶️ Running Docker container..."
	docker run -d --name $(CONTAINER_NAME) -p $(PORT):8000 $(IMAGE_NAME):$(TAG)

docker-stop:
	@echo "🛑 Stopping and removing container..."
	docker stop $(CONTAINER_NAME) && docker rm $(CONTAINER_NAME)

docker-clean:
	@echo "🧹 Cleaning Docker images..."
	docker rmi -f $(IMAGE_NAME):$(TAG)

docker-push: docker-build
	@echo "🚀 Pushing image to Docker Hub..."
	docker push $(IMAGE_NAME):$(TAG)

# ============================================================
# 🧼 Cleanup
# ============================================================
clean:
	@echo "🧹 Cleaning generated files..."
	rm -rf $(MODEL_DIR) data/data_cleaned.csv data/predictions.csv
	find . -type d -name "__pycache__" -exec rm -rf {} +

# Default target
all: train evaluate
