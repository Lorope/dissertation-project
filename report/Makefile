# Output goes to out_dir/

TARGET  := main_updated
OUTDIR  := out_dir
LATEXMK := latexmk -pdf -outdir=$(OUTDIR) -interaction=nonstopmode -halt-on-error

.PHONY: all watch clean archive

all:
	$(LATEXMK) $(TARGET).tex

watch:
	$(LATEXMK) -pvc $(TARGET).tex

clean:
	$(LATEXMK) -C -outdir=$(OUTDIR) $(TARGET).tex

archive: all
	rm -f archive.zip
	zip -r archive.zip Figures/ Makefile *.tex *.bib $(OUTDIR)/$(TARGET).pdf
