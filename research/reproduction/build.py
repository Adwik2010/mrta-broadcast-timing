from pathlib import Path
import os, shutil, sys, subprocess, tempfile, re


def build():
    root = Path.cwd()
    paper = root / "manuscript"
    with tempfile.TemporaryDirectory(prefix="robot-paper-") as scratch:
        tmp = Path(scratch)
        for glob in ["*.cls", "*.bst", "*.tex", "*.bib"]:
            for file in paper.glob(glob):
                shutil.copy2(file, tmp / file.name)
        for fig in (root / "figures").glob("Fig*.pdf"):
            shutil.copy2(fig, tmp / fig.name)
        latex = [
            "pdflatex",
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "paper.tex",
        ]
        for cmd in [latex, ["bibtex", "paper"], latex, latex, latex]:
            c = subprocess.run(cmd, cwd=tmp, capture_output=True)
            res = c.stdout.decode("utf-8", "replace")
            if cmd[0] == "bibtex":
                print(res)
            if c.returncode:
                print(res[-2500:].encode("ascii", "replace").decode())
                raise RuntimeError(cmd)
        log = (tmp / "paper.log").read_text(errors="replace")
        issues = [
            line
            for line in log.splitlines()
            if any(x in line for x in ("Warning", "Overfull", "undefined", "multiply defined"))
        ]
        print("\n".join(issues))
        print(res[-130:])
        if any("undefined" in line or "multiply defined" in line for line in issues):
            raise RuntimeError("check references")
        shutil.copy2(tmp / "paper.pdf", paper / "paper.pdf")
        if "--log" in sys.argv:
            target = Path(sys.argv[sys.argv.index("--log") + 1])
            for ext in ["log", "bbl", "blg", "aux"]:
                shutil.copy2(tmp / ("paper." + ext), target / ("paper." + ext))


if __name__ == "__main__":
    build()
