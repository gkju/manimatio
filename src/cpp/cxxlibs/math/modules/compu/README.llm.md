The `compu` directory contains tensor, vector, and matrix storage and layout
helpers and the plain-value matrix inverse API. Its LU implementation is in
`../../src/evaluation/cpu/linear_algebra.cpp`; CPU tensor operations live in
`../evaluation/cpu`. The code in this
directory has been largely LLM-authored and end users should rely on the user
facing API only. The decision to use a large amount of LLM-generated code (as
opposed to blas/glm) for tensor ops has been mainly motivated by the need for
tight interop between `compu` and expressions. Modern LLMs are very good at writing
tensor kernels also and most of the design decisions are made clear by jax/numpy
docs.
