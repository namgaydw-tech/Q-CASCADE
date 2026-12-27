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

The measured host was Windows 11 build 26320 on an AMD Ryzen 7 7840HS
with 8 physical and 16 logical cores. The profiling process reported
16.44 GB of visible RAM and 1.58 GB available at baseline. The installed
RTX 4050 Laptop GPU reports 6,141 MiB under NVIDIA driver 617.48. V4 used
Python 3.13.11 and PyTorch 2.16.0+cpu, which reported CUDA unavailable.
The development reference scorer completed 12 exact fields each at 3
and 4 qubits, at 17.14 and 8.81 exact evolutions per second respectively.
These are fixture throughput measurements. The manuscript evidence ledger
keeps historical GPU and dataset wall costs separate from new CPU work.
