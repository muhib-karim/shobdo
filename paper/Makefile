.PHONY: check pdf clean

check:
	python3 -m scripts.reporting.cli --target paper --check

generate:
	python3 -m scripts.reporting.cli --target paper

pdf: generate
	pdflatex -interaction=nonstopmode shobdo_paper.tex
	bibtex shobdo_paper || true
	pdflatex -interaction=nonstopmode shobdo_paper.tex
	pdflatex -interaction=nonstopmode shobdo_paper.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.pdf
