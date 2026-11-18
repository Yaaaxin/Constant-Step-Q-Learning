"""Package only the anonymous certificate and illustration files needed for review."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'dist'
BUNDLE = OUT / 'supplement'
FILES = [
    'certify_phase.py', 'certify_three_state.py', 'certify_cycle.cpp', 'result_io.py',
    'cycle_family_check.py', 'gamma_one_check.py', 'asynchronous_theory.py',
    'switching_theory.py', 'separation_check.py',
    'controls/one_state_binary_rr.json', 'controls/three_state_control.json',
    'results/one_state_rr_improved_certificate.json', 'results/three_state_certificate.json',
    'results/asynchronous_certificate.json', 'results/phase_results.json',
    'results/separation_paired_binary.json', 'results/extrapolate_results.json',
    'results/maxpath_tabular_results.json', 'results/illustration_models.json', 'paper/make_figures.py',
]

FORMAL_FILES = ['Audit.lean', 'COVERAGE.md', 'DecisionExponent.lean', 'DecisionExponent/Arithmetic.lean', 'DecisionExponent/ChangeOfMeasure.lean', 'DecisionExponent/ExactMemory.lean', 'DecisionExponent/LogCosh.lean', 'DecisionExponent/ODEEstimates.lean', 'DecisionExponent/Perturbation.lean', 'DecisionExponent/RREntry.lean', 'README.md', 'lake-manifest.json', 'lakefile.lean', 'lean-toolchain', 'verify.py']

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    BUNDLE.mkdir()
    for rel in FILES:
        dst = BUNDLE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = (ROOT / rel).read_text()
        if rel == 'controls/one_state_binary_rr.json':
            data = json.loads(text)
            data.pop('proposal_only', None)
            text = json.dumps(data, indent=1) + '\n'
        elif rel == 'results/extrapolate_results.json':
            data = json.loads(text)
            text = json.dumps({key: data[key] for key in ('maxpath', 'tau_check', 'sim2', 'sim2_frozen')}, indent=1) + '\n'
        elif rel == 'results/separation_paired_binary.json':
            data = json.loads(text)
            data.pop('theory', None)
            text = json.dumps(data, indent=1) + '\n'
        elif rel == 'results/illustration_models.json':
            text = re.sub(r' at source commit [a-f0-9]{40}', '', text)
        elif rel == 'certify_phase.py':
            # The numerical proposal generator is unnecessary for verifying
            # supplied fixed controls and contains an identifying commit hash.
            a, b = text.index('\ndef prepare('), text.index('\ndef main():')
            text = text[:a] + text[b:]
            text = text.replace('choices=("prepare", "cert")', 'choices=("cert",)')
            old = '''    if args.command == "prepare":
        result = prepare(args.output or args.control)
    else:
        result = certify(args.control)
        atomic_json(args.output or RESULT, result)'''
            new = '''    result = certify(args.control)
    atomic_json(args.output or RESULT, result)'''
            if old not in text:
                raise ValueError('certificate CLI source has changed')
            text = text.replace(old, new).replace('Turn the binary RR path in PHASE.md into', 'Check the supplied binary RR path with')
            text = text.replace('`prepare` uses numerical shooting only to propose a control. `cert` is independent of\nthat search: it reads', '`cert` runs no path search. It reads')
            text = text.replace('using SEPARATION.md Section 4', 'using Appendix A.5 of the paper')
        dst.write_text(text)
    for rel in FORMAL_FILES:
        dst = BUNDLE / 'formal' / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / 'formal' / rel, dst)
    shutil.copyfile(HERE / 'SUPPLEMENT_README.md', BUNDLE / 'README.md')
    shutil.copyfile(HERE / 'reproduce.py', BUNDLE / 'reproduce.py')
    shutil.copyfile(ROOT / 'release/requirements.txt', BUNDLE / 'requirements.txt')
    license_text = (ROOT / 'release/LICENSE.txt').read_text().replace('Yaxin Zheng', 'Anonymous author(s)')
    (BUNDLE / 'LICENSE.txt').write_text(license_text)
    # Only identifying proposal metadata was removed. Keep the checksum of
    # the actual anonymous control bytes consistent with the reference output.
    ref = BUNDLE / 'results/one_state_rr_improved_certificate.json'
    data = json.loads(ref.read_text())
    data['control_sha256'] = hashlib.sha256((BUNDLE / 'controls/one_state_binary_rr.json').read_bytes()).hexdigest()
    ref.write_text(json.dumps(data, indent=1) + '\n')
    names = sorted(p.relative_to(BUNDLE).as_posix() for p in BUNDLE.rglob('*') if p.is_file())
    if len(names) != 24 + len(FORMAL_FILES):
        raise ValueError(f'Unexpected supplement file count: {len(names)}')
    forbidden = re.compile(r'Yaxin|Zheng|Saclay|Yaaaxin|github\.com/Yaaaxin', re.I)
    commit_hash = re.compile(r'(?<![a-f0-9])[a-f0-9]{40}(?![a-f0-9])', re.I)
    for name in names:
        text = (BUNDLE / name).read_text()
        if forbidden.search(text):
            raise ValueError(f'Identifying text remains: {name}')
        # Public dependency revisions are required for reproducibility. Only
        # the exact revisions in the pinned Lake manifest are exempted.
        if name == 'formal/lake-manifest.json':
            manifest = json.loads(text)
            for package in manifest['packages']:
                revision = package['rev']
                if not re.fullmatch(r'[a-f0-9]{40}', revision):
                    raise ValueError('Invalid dependency revision')
                text = text.replace(revision, '')
        if commit_hash.search(text):
            raise ValueError(f'Identifying commit hash remains: {name}')
    target = OUT / 'coupled_q_learning_tmlr_supplement.zip'
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in names:
            info = zipfile.ZipInfo('supplement/' + name, date_time=(2026, 11, 18, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (BUNDLE / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    print(target)
    print('Files:', len(names), 'Bytes:', target.stat().st_size)

if __name__ == '__main__':
    main()
