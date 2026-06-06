.PHONY: install lint test preprocess train all docker-build docker-run

install:
	pip install -r requirements.txt

lint:
	flake8 src tests

test:
	pytest -q

preprocess:
	python -m src.preprocessing

train:
	python -m src.modeling

all: preprocess train test

docker-build:
	docker build -t social-media-ml .

docker-run:
	docker compose run --rm ml_project
