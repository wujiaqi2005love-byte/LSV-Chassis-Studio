export PYTHONPATH := src:.
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
.PHONY: reproduce test report
reproduce:
	python3 -m experiments.run --config configs/study.yaml
test:
	MPLCONFIGDIR=/tmp/mpl python3 -m unittest discover -s tests
report:
	python3 -m experiments.report

.PHONY: roads repeat r2
roads:
	python3 -m experiments.roads
repeat:
	python3 -m experiments.repeat
r2:
	python3 -m experiments.r2
	node tests/workbench.cjs results/study/Chassis-R2.html

.PHONY: catalog ten
catalog:
	LSV_NO_BROWSER=1 python3 -m app.catalog catalog/example
	node tests/catalog.cjs results/catalog/demo/Catalog.html
ten:
	python3 -m experiments.repeat --out results/ten

.PHONY: drive
drive:
	LSV_NO_BROWSER=1 python3 -m app.drive --demo

.PHONY: r5
r5:
	LSV_NO_BROWSER=1 python3 -m app.r5 --rebuild
	node tests/inverse.cjs

.PHONY: r6
r6:
	LSV_NO_BROWSER=1 python3 -m app.r6 --demo
	node tests/twin.cjs

.PHONY: r7
r7:
	LSV_NO_BROWSER=1 python3 -m app.r7 --demo
	node tests/learn.cjs

.PHONY: r8 studio
r8 studio:
	MPLCONFIGDIR=/tmp/mpl LSV_NO_BROWSER=1 python3 -m app.r8 --demo
	node tests/studio.cjs
