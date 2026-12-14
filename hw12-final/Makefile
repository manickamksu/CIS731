# make verify = lockfile + digest checks, contract tests, gold-standard gate, headline-metric reproduction
PY ?= python
LOCK_SHA = 4601227919ca68ccab15388acbc397c3966c71d3fece6d93c44dce2f38bb326a

.PHONY: verify lock-check digest-check test gold-gate reproduce smoke install pin-digest

verify: lock-check digest-check test gold-gate reproduce
	@echo "verify: ALL CHECKS PASSED"

install:
	$(PY) -m pip install -r requirements.lock

lock-check:
	@echo "$(LOCK_SHA)  requirements.lock" | sha256sum -c -

digest-check:
	@grep -Eq '^FROM .+@sha256:[0-9a-f]{64}' Dockerfile || (echo "Dockerfile base image is not pinned by digest (run make pin-digest)"; exit 1)

test:
	$(PY) -m pytest -q tests

gold-gate:
	@$(PY) -c "import pandas as pd,sys; n=len(pd.read_csv('outputs/tables/gold_standard.csv')); print('gold n =',n); sys.exit(0 if 50<=n<=200 else 1)"

reproduce:
	$(PY) reproduce.py

smoke:
	$(PY) predict.py --input smoke_input.csv

pin-digest:
	docker pull python:3.13-slim
	@D=$$(docker inspect --format='{{index .RepoDigests 0}}' python:3.13-slim | cut -d@ -f2); \
	sed -i "s/@sha256:[A-Za-z0-9_]*/@$$D/" Dockerfile; grep FROM Dockerfile
