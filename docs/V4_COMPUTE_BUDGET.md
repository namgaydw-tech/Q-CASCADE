# V4 compute budget

Use the local Windows host and single-threaded Torch and BLAS. Run at most
one inference or trajectory worker at a time in the V4 benchmark, except
where registered independent resource controls require otherwise. Charge
child CPU separately from parent CPU and keep GPU execution separate.

| Work package | Initial ceiling |
|---|---|
| Inference development pilot | Six cold CPU processes, 24 requests per persistent mode, four proposals per request, and 120 s startup supervision per process |
| Light ranker development | Bounded archived-label runs with three seeds and no tuning on the compiler holdout |
| Compiler comparison | Fixed 0.72 s primary allowance per root and arm, with separately declared exploratory margins and test count |
| Trajectory evaluation | Width-specific wall caps, a fixed outer quota, and bounded inner draws |
| Repeat deployment | Use 1, 10, 100, 1,000 and 10,000 requests, separating measured request samples and projections |

Registered study configs contain exact counts and seed namespaces. Stop at a
study's registered cap. Energy and larger workloads require measured
instrumentation or an explicit unresolved status.
