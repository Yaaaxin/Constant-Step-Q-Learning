"""Build the manuscript and vector figures without new research computations."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
OUT = ROOT / 'output/pdf'


def run(args, *, cwd=ROOT, env=None, source=None):
    result = subprocess.run(list(map(str, args)), cwd=cwd, env=env, input=source,
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    return result


def tex_environment():
    env = os.environ.copy()
    probe = subprocess.run(['kpsewhich', 'article.cls'], env=env,
                           capture_output=True, text=True)
    if probe.returncode and Path('/usr/share/texlive/texmf-dist').exists():
        # Fallback for installations with packages but no filename database.
        env['TEXINPUTS'] = ('.:/usr/share/texlive/texmf-dist/tex//:'
                            '/usr/share/texmf/tex//:'
                            '/usr/share/texlive/texmf-dist/fonts/misc//:')
        env['TEXFONTS'] = ('.:/usr/share/texlive/texmf-dist/fonts//:'
                          '/usr/share/texmf/fonts//:')
        env['OPENTYPEFONTS'] = ('.:/usr/share/texmf/fonts/opentype//:'
                               '/usr/share/texlive/texmf-dist/fonts/opentype//:')
        env['TTFONTS'] = '.:/usr/share/fonts/truetype//:'
    probe = subprocess.run(['kpsewhich', '-engine=xetex', 'xelatex.fmt'], env=env,
                           capture_output=True, text=True)
    if probe.returncode:
        cache = ROOT / 'tmp/pdfs/tex-cache'
        cache.mkdir(parents=True, exist_ok=True)
        env['TEXFORMATS'] = f'{cache}//:'
        if not (cache / 'xelatex.fmt').exists():
            run(['xelatex', '-ini', '-jobname=xelatex', '-progname=xelatex',
                 '-etex', '-interaction=nonstopmode', '-halt-on-error',
                 f'-output-directory={cache}', 'xelatex.ini'], env=env)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', action='store_true', help='build the versioned preprint PDF')
    args = parser.parse_args()
    jobname = 'coupled_q_learning_v1' if args.release else 'coupled_q_learning_draft'
    for program in ('pandoc', 'xelatex', 'kpsewhich'):
        if not shutil.which(program):
            raise RuntimeError(f'Missing build dependency: {program}')
    OUT.mkdir(parents=True, exist_ok=True)
    run([sys.executable, PAPER / 'make_figures.py'])
    md = (PAPER / 'MANUSCRIPT.md').read_text()
    for name in ('paper_phase', 'paper_control', 'paper_three_state'):
        md = md.replace(f'figures/{name}.svg', f'figures/{name}.pdf')
    result = run(['pandoc', '--from=markdown', '--to=latex', '--standalone',
                  '--citeproc', f'--bibliography={PAPER / "references.bib"}',
                  f'--resource-path={PAPER}',
                  f'--include-in-header={PAPER / "layout.tex"}',
                  '-V', 'geometry:margin=22mm', '-V', 'fontsize:11pt',
                  '-V', 'mainfont=Latin Modern Roman',
                  '-V', 'mathfont=Latin Modern Math',
                  '-V', 'colorlinks=true'], source=md)
    (PAPER / 'manuscript.tex').write_text(result.stdout)
    env = tex_environment()
    for _ in range(2):
        run(['xelatex', '-interaction=nonstopmode', '-halt-on-error',
             f'-jobname={jobname}', f'-output-directory={OUT}',
             'manuscript.tex'], cwd=PAPER, env=env)
    log = (OUT / f'{jobname}.log').read_text()
    if 'Overfull' in log:
        raise RuntimeError('Layout overflow: inspect the TeX log before releasing the PDF')
    pdf = OUT / f'{jobname}.pdf'
    if not pdf.exists() or pdf.stat().st_size < 10000:
        raise RuntimeError('PDF build failed')
    print(pdf)


if __name__ == '__main__':
    main()

