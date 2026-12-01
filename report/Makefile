# Build the report locally with Tectonic (brew install tectonic). Output: build/main.pdf
# Overleaf builds the same sources with pdfLaTeX; no Makefile needed there.
.PHONY: all clean zip

all: build/main.pdf

build/main.pdf: main.tex refs.bib $(wildcard sections/*.tex) $(wildcard figures/*)
	@mkdir -p build
	tectonic --keep-logs --outdir build main.tex

# Zip for Overleaf "New Project > Upload Project" (sources only).
zip:
	@mkdir -p build
	rm -f build/report-overleaf.zip
	zip -r build/report-overleaf.zip main.tex refs.bib sections figures -x '*.DS_Store'

clean:
	rm -rf build
