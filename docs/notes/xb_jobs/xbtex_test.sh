#!/bin/bash
# Synthetic test of experiments/xb_tex.py (never touches results/).  CPU job.
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:15:00
#SBATCH --requeue
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,megabot,ripl-s1,gundam,kitt,nestor,samantha,voltron,jill,gideon,walle,xaea-12,spot,cyborg,heistotron,major,baymax
#SBATCH -o /coc/flash10/ksingara3/.claude_tmp/pp/xbtex_%x_%j.out
cd /coc/flash10/ksingara3/flawed-composition-vlas
export PYTHONIOENCODING=utf-8
PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
T=/coc/flash10/ksingara3/.claude_tmp/xb_tex_test
echo "[xbtex] $(date) $(hostname)"
$PY experiments/xb_tex_fake.py $T || exit 1
$PY experiments/xb_tex.py --xb $T --out $T/xb_tables.tex || exit 1
cat $T/xb_tables.tex
if command -v pdflatex >/dev/null; then
  printf '%s\n' '\documentclass{article}\usepackage{booktabs}\usepackage[margin=1cm,landscape]{geometry}\begin{document}\input{xb_tables.tex}\end{document}' > $T/doc.tex
  (cd $T && pdflatex -interaction=nonstopmode doc.tex | tail -5; ls -la doc.pdf)
else
  echo "pdflatex not available"
fi
echo "exit=$? | $(date)"
