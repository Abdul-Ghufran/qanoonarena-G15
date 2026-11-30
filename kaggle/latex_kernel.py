# CPU-only Kaggle kernel that compiles report/section.tex to PDF (no LaTeX on the laptop).
import glob, os, shutil, subprocess
src = os.path.dirname(glob.glob("/kaggle/input/**/section.tex", recursive=True)[0])
work = "/kaggle/working/report"
os.makedirs(work, exist_ok=True)
for f in os.listdir(src):
    dst = os.path.join(work, *f.split("__"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(os.path.join(src, f), dst)
subprocess.run("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y texlive-latex-base "
               "texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended > /dev/null", shell=True)
os.chdir(work)
for _ in range(2):
    r = subprocess.run("pdflatex -interaction=nonstopmode section.tex", shell=True, capture_output=True, text=True)
print(r.stdout[-3000:])
print("PDF:", os.path.exists("section.pdf"))
