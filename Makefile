# Reproduce everything:  make all   (about 2 hours on a 10-core Apple M4; needs a C compiler with blocks, e.g. clang on macOS)
# Large outputs (results/cache, results/film: ~1.1 GB of angle files for the film) are not in git; they are regenerated here.
PY ?= python

all: nchain/nchain
	$(PY) run.py all

nchain/nchain: nchain/nchain.c
	clang -O3 -fblocks -o nchain/nchain nchain/nchain.c -lm

validate: nchain/nchain
	$(PY) run.py validate

results:
	$(PY) run.py results

clean:
	rm -rf results/cache results/film nchain/nchain

.PHONY: all validate results clean
