"""Create the minimal, explicit supplement file set. No research is recomputed."""
from pathlib import Path
import json, shutil, zipfile
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"release/dist"
BUNDLE=OUT/"supplement"
FILES=[
"certify_phase.py","certify_three_state.py","certify_cycle.cpp","result_io.py",
"cycle_family_check.py","gamma_one_check.py",
"asynchronous_theory.py","switching_theory.py","separation_check.py",
"controls/one_state_binary_rr.json","controls/three_state_control.json",
"results/one_state_rr_improved_certificate.json","results/three_state_certificate.json",
"results/asynchronous_certificate.json","results/phase_results.json",
"results/separation_paired_binary.json","results/extrapolate_results.json",
"results/maxpath_tabular_results.json","results/illustration_models.json","paper/make_figures.py"
]
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if BUNDLE.exists(): shutil.rmtree(BUNDLE)
    BUNDLE.mkdir()
    for rel in FILES:
        dst=BUNDLE/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        if rel=="results/extrapolate_results.json":
            old=json.loads((ROOT/rel).read_text())
            keep=["maxpath","tau_check","sim2","sim2_frozen"]
            dst.write_text(json.dumps({k:old[k] for k in keep},indent=1)+"\n")
        elif rel=="results/separation_paired_binary.json":
            old=json.loads((ROOT/rel).read_text())
            old.pop("theory",None)  # obsolete annotation of an earlier, weaker bound
            dst.write_text(json.dumps(old,indent=1)+"\n")
        else: shutil.copyfile(ROOT/rel,dst)
    for name in ["README.md","LICENSE.txt","requirements.txt","reproduce.py"]:
        shutil.copyfile(ROOT/"release"/name,BUNDLE/name)
    names=sorted(p.relative_to(BUNDLE).as_posix() for p in BUNDLE.rglob("*") if p.is_file())
    assert len(names)==len(FILES)+4
    assert all(not n.startswith(("tmp/","verification_output/")) for n in names)
    forbidden=["NOTES.md","PROPOSAL.md","REFERENCE_AUDIT.md","__pycache__", ".log",".aux",".png"]
    assert all(not any(x in n for x in forbidden) for n in names)
    target=OUT/"coupled_q_learning_supplement_v1.zip"
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for rel in names:
            info=zipfile.ZipInfo("supplement/"+rel,date_time=(2026,11,13,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,(BUNDLE/rel).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    print(target)
    print("Supplement files:",len(names),"Archive bytes:",target.stat().st_size)
if __name__=="__main__":main()

