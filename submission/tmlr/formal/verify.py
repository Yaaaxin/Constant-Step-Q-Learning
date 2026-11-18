"""Compile the scoped proofs and reject nonstandard transitive proof axioms."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parent


def main():
    commands = [['lake', 'build', '--wfail'],
                ['lake', 'env', 'lean', '-DwarningAsError=true', 'Audit.lean']]
    records = []
    log = []
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log.append('$ ' + ' '.join(command) + '\n' + result.stdout)
        records.append({'command': command, 'returncode': result.returncode})
        if result.returncode:
            (ROOT / 'verification-failed.log').write_text('\n'.join(log))
            raise SystemExit(result.stdout)
    match = re.search(r'Axiom audit passed for (\d+) project theorems', log[-1])
    if not match:
        raise SystemExit('Missing successful compiled-environment axiom audit')
    version = subprocess.check_output(['lean', '--version'], cwd=ROOT, text=True).strip()
    files = sorted(list(ROOT.glob('*.lean')) + list((ROOT / 'DecisionExponent').glob('*.lean')) +
                   [ROOT / 'lean-toolchain', ROOT / 'lake-manifest.json', ROOT / 'verify.py'])
    report = {'status': 'passed', 'lean': version, 'mathlib_tag': 'v4.19.0',
              'commands': records, 'audited_project_theorems': int(match[1]),
              'allowed_axioms': ['propext', 'Classical.choice', 'Quot.sound'],
              'sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in files}}
    (ROOT / 'verification.log').write_text('\n'.join(log))
    (ROOT / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Passed: {match[1]} compiled project theorems; verification.json records source hashes.')


if __name__ == '__main__':
    main()
