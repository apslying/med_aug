# Source before running pdflatex/latexmk on HPRC Grace:  source scripts/texenv.sh
# The module's default TEXMF searches texmf-dist without '!!', so any file missing from the ls-R index
# (hyperref asks for e.g. pd1enc.dfu, hyperref.cfg, JOBNAME.out) triggers a full disk walk of texmf-dist
# on the shared filesystem that takes > 10 min. '!!' restricts lookups to the ls-R database.
module load GCC/13.2.0
module load texlive/20230313
export TEXMF="{!!/sw/eb/sw/texlive/20230313-GCC-13.2.0/texmf-var,!!/sw/eb/sw/texlive/20230313-GCC-13.2.0/texmf-dist}"
