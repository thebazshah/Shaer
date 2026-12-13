# Paper for ICIT (December 2026)

Shorter version of the research paper, formatted with the IEEE conference template (`\documentclass[conference]{IEEEtran}`, `IEEEtran.bst`, `cite` package; US Letter by default, add `a4paper` to the class options if the ICIT call asks for A4). It needs **LuaLaTeX** (recommended) or XeLaTeX, BibTeX, and the fonts TeX Gyre Termes and Amiri; a full TeX Live (`texlive-full`) has everything.

## Build

```bash
cd paper-icit-dec-2026
latexmk main.tex
```

`latexmkrc` selects LuaLaTeX, runs BibTeX and repeats until the cross-references are stable (the first pass always prints `??` for every section, table, figure and citation; this is normal and goes away by itself). XeLaTeX also works: `latexmk -xelatex main.tex`.

If you compile from an editor (TeXstudio, TeXworks, VS Code), choose **LuaLaTeX** as the compiler and **BibTeX** as the bibliography tool, and compile **at least three times** (LaTeX, BibTeX, LaTeX, LaTeX). A single run, or a run without BibTeX, leaves `Section ??`, `Table ??` and `[?]` in the PDF.

Clean: `latexmk -C`.
