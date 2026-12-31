reproduce:
	python reproduce.py

test:
	python -m pytest -q test_stack.py

train:
	python reproduce.py --train
