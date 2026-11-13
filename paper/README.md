# Preprint source and release build

Edit MANUSCRIPT.md. The versioned PDF is ../output/pdf/coupled_q_learning_v1.pdf.

Build the paper:

    python paper/build.py --release

Create the minimal supplement:

    python release/package.py

The build formats the paper and saved figure data. It does not run path optimization or new simulations. It requires Pandoc, XeLaTeX and the numerical Python libraries.

The form values and the two-file upload list are in ../release/PUBLISH.md. The reference audit is REFERENCE_AUDIT.md. These preparation files are not part of the public supplement.

The written probability proofs retain their stated assumptions. Exact arithmetic certifies numerical inequalities, not the complete probability proofs.
