"""Build the anonymous submission with the unmodified official TMLR style."""
from pathlib import Path
import os
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'output/pdf'
TITLE = 'Local Moment Agreement Does Not Preserve Decision Exponents in Coupled Q-Learning'

def run(args, *, source=None, env=None, cwd=HERE):
    result = subprocess.run(list(map(str, args)), cwd=cwd, env=env,
                            input=source, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError((result.stdout + '\n' + result.stderr)[-16000:])
    return result.stdout

def environment():
    env = os.environ.copy()
    probe = subprocess.run(['kpsewhich', 'article.cls'], env=env, capture_output=True)
    if probe.returncode and Path('/usr/share/texlive/texmf-dist').exists():
        env['TEXINPUTS'] = '.:/usr/share/texlive/texmf-dist/tex//:/usr/share/texmf/tex//:/usr/share/texlive/texmf-dist/fonts/misc//:'
        env['TEXFONTS'] = '.:/usr/share/texlive/texmf-dist/fonts//:/usr/share/texmf/fonts//:'
        env['OPENTYPEFONTS'] = '.:/usr/share/texmf/fonts/opentype//:/usr/share/texlive/texmf-dist/fonts/opentype//:'
        env['TTFONTS'] = '.:/usr/share/fonts/truetype//:'
        env['ENCFONTS'] = '.:/usr/share/texmf/fonts/enc//:/usr/share/texlive/texmf-dist/fonts/enc//:'
    probe = subprocess.run(['kpsewhich', '-engine=xetex', 'xelatex.fmt'], env=env, capture_output=True)
    if probe.returncode:
        cache = HERE / 'tmp/tex-cache'
        cache.mkdir(parents=True, exist_ok=True)
        env['TEXFORMATS'] = f'{cache}//:'
        if not (cache / 'xelatex.fmt').exists():
            run(['xelatex', '-ini', '-jobname=xelatex', '-progname=xelatex', '-etex',
                 '-interaction=nonstopmode', '-halt-on-error',
                 f'-output-directory={cache}', 'xelatex.ini'], env=env)
    return env

def convert(md):
    for name in ('paper_phase', 'paper_control', 'paper_three_state'):
        md = md.replace(f'](figures/{name}.svg)', f'](figures/{name}.pdf){{width=100%}}')
    md = re.sub(r'^(#{1,3}) (?:\d+(?:\.\d+)*\.?|[A-Z]\.\d+\.) ', r'\1 ', md, flags=re.M)
    md = re.sub(r'^# Appendix [A-Z]\. ', '# ', md, flags=re.M)
    tex = run(['pandoc', '--from=markdown', '--to=latex', '--natbib', '--wrap=none'], source=md)
    # The paper's tables are short: never let longtable split one across pages.
    tex = re.sub(r'\\begin\{longtable\}.*?\\end\{longtable\}',
                 lambda m: m.group(0).replace('}\\tabularnewline\n', '}\\\\*\n').replace('\\\\\n', '\\\\*\n'),
                 tex, flags=re.S)
    return tex.replace('width=1\\textwidth,height=\\textheight', 'width=\\linewidth,keepaspectratio')

def main():
    for program in ('pandoc', 'xelatex', 'bibtex', 'kpsewhich', 'xdvipdfmx'):
        if not shutil.which(program):
            raise RuntimeError(f'Missing build dependency: {program}')
    OUT.mkdir(parents=True, exist_ok=True)
    if not all((HERE / f'figures/{n}.pdf').exists() for n in ('paper_phase', 'paper_control', 'paper_three_state')):
        subprocess.run(['python3', str(ROOT / 'paper/make_figures.py')], cwd=ROOT, check=True)
        (HERE / 'figures').mkdir(exist_ok=True)
        for n in ('paper_phase', 'paper_control', 'paper_three_state'):
            shutil.copyfile(ROOT / f'paper/figures/{n}.pdf', HERE / f'figures/{n}.pdf')
    md = (HERE / 'MANUSCRIPT.md').read_text()
    abstract, body = md.split('# 1. Introduction', 1)
    abstract = abstract.split('## Abstract {.unnumbered}', 1)[1].strip()
    abstract = abstract.replace('RR', r'\mbox{RR}')
    body, appendices = body.split('# References {.unnumbered}', 1)
    appendices = appendices.split('# Appendix A.', 1)[1]
    main_tex = convert('# 1. Introduction' + body)
    appendix_tex = convert('# Appendix A.' + appendices)
    preamble = r'''\documentclass[10pt]{article}
\usepackage{tmlr}
\usepackage{amsmath,amssymb,mathtools}
\usepackage{graphicx}
\usepackage{booktabs,longtable,array,calc}
\usepackage{hyperref}
\usepackage{xurl}
\usepackage{url}
\usepackage{placeins}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\passthrough}[1]{#1}
\hypersetup{hidelinks,pdftitle={TITLE},pdfauthor={},pdfsubject={Anonymous TMLR submission},pdfkeywords={Q-learning,large deviations,decision errors,extrapolation}}
\title{Local Moment Agreement Does Not Preserve\\Decision Exponents in Coupled Q-Learning}
\author{Anonymous authors}
\begin{document}
\maketitle
\begin{abstract}
'''.replace('TITLE', TITLE)
    tex = (preamble + convert(abstract) + '\n\\end{abstract}\n' + main_tex
           + '\n\\FloatBarrier\n\\bibliographystyle{tmlr}\n\\bibliography{references}\n'
           + '\\clearpage\n\\appendix\n' + appendix_tex + '\n\\end{document}\n')
    (HERE / 'manuscript.tex').write_text(tex)
    env = environment()
    job = 'coupled_q_learning_tmlr_anonymous'
    for suffix in ('.aux', '.out', '.bbl', '.blg', '.log', '.xdv', '.pdf'):
        (OUT / f'{job}{suffix}').unlink(missing_ok=True)
    compile_args = ['xelatex', '-no-pdf', '-interaction=nonstopmode', '-halt-on-error',
                    f'-jobname={job}', f'-output-directory={OUT}', 'manuscript.tex']
    run(compile_args, env=env)
    bibenv = env.copy()
    bibenv['BIBINPUTS'] = f'{HERE}:'
    bibenv['BSTINPUTS'] = f'{HERE}:'
    run(['bibtex', job], env=bibenv, cwd=OUT)
    for _ in range(2):
        run(compile_args, env=env)
    driver = ['xdvipdfmx', '-q']
    # Some minimal TeX installations have the fonts but no generated default
    # map. Loading installed maps restores the official Latin Modern fonts.
    for fontmap in (
        '/usr/share/texmf/fonts/map/dvips/lm/lm.map',
        '/usr/share/texlive/texmf-dist/fonts/map/dvips/amsfonts/cm.map',
        '/usr/share/texlive/texmf-dist/fonts/map/dvips/amsfonts/symbols.map',
    ):
        if Path(fontmap).exists():
            driver += ['-f', fontmap]
    run(driver + ['-o', OUT / f'{job}.pdf', OUT / f'{job}.xdv'], env=env)
    log = (OUT / f'{job}.log').read_text()
    problems = [line for line in log.splitlines() if 'Overfull' in line or 'undefined' in line.lower()]
    if problems:
        raise RuntimeError('Resolve PDF build warnings:\n' + '\n'.join(problems))
    print(OUT / f'{job}.pdf')

if __name__ == '__main__':
    main()
