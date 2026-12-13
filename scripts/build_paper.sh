#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo 'Usage: bash scripts/build_paper.sh NEW_OUTPUT_DIRECTORY' >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
command -v pdflatex >/dev/null
command -v bibtex >/dev/null

mkdir -- "$1"
out=$(cd -- "$1" && pwd)
cp -- "$root/paper/main.tex" "$root/paper/biblio.bib" "$root/paper/JHEP.bst" \
    "$root/paper/jcappub.sty" "$out/"
cp -R -- "$root/paper/chapters" "$root/paper/images" "$out/"
cd "$out"

pdflatex -interaction=nonstopmode -halt-on-error main.tex > pdflatex-first.log
bibtex main > bibtex.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pdflatex-second.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pdflatex-final.log
printf '%s\n' "$out/main.pdf"
if rg -n 'undefined|Warning--' pdflatex-final.log bibtex.log; then
    echo 'Review the bibliography and reference warnings before release.' >&2
fi
