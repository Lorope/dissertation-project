# Output goes to out_dir/

TARGET  := main_updated
OUTDIR  := out_dir
LATEXMK := latexmk -pdf -synctex=1 -outdir=$(OUTDIR) -interaction=nonstopmode -halt-on-error

.PHONY: all watch clean archive

all:
	$(LATEXMK) $(TARGET).tex

watch:
	$(LATEXMK) -pvc $(TARGET).tex

clean:
	$(LATEXMK) -C -outdir=$(OUTDIR) $(TARGET).tex

archive: all
	rm -f archive.zip
	zip -r archive.zip assets/ Makefile *.tex *.bib $(OUTDIR)/$(TARGET).pdf
