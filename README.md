# MGHipSTR

Haplotype-based STR calling for single samples and joint genotyping, based on HipSTR 0.7. Optimizes decoding, alignment and stutter scoring.

This repository builds on [tfwillems/HipSTR](https://github.com/tfwillems/HipSTR). See the [baseline documentation](https://github.com/MikeGong1/MGHipSTR/blob/12e989be4a8f9ab59f0c4c5da3784b82018cac82/README.md) and the [MG source revision](https://github.com/MikeGong1/MGHipSTR/tree/c558335fa3287aa2a06784253dd0844d9b9f5b27) for the two code snapshots.

## What changed

- [src/cpu_kernels.h](src/cpu_kernels.h) — Chooses scalar, AVX2 or AVX-512 routines at runtime. The alignment kernel retains the serial insertion dependency while processing independent match and deletion cells.
- [src/seq_stutter_genotyper.cpp](src/seq_stutter_genotyper.cpp) — Reuses integer-log calculations during stutter scoring.
- [lib/htslib/cram/cram_io.c](lib/htslib/cram/cram_io.c) — Uses the declared output size to decompress CRAM blocks with libdeflate when enabled. The optional reader patches in scripts/cpu/dependencies target specific HTSlib versions.

## Performance and memory

HipSTR 0.7 versus the optimized build. One logical CPU per run. The first two rows used Xeon Platinum 8358, two pairs in opposite order. Single-sample times are medians across eight runs on four regional inputs from a panel enriched for callable loci. The single-sample build used a modified HTSlib 1.25 with compatible NM encoding. Joint calling used a 1.9-compatible reader. The synthetic test used four pairs on Xeon Gold 6330.

These measurements come from development builds. Unless specified otherwise, elapsed time and peak RSS are medians across runs. A fresh build can differ with the compiler, linked libraries and input. Times are wall-clock seconds. Speedup is baseline time divided by MG time. Peak RSS is in MiB. Negative RSS changes indicate savings.

| Workload | Baseline (s) | MG (s) | Speedup | Baseline RSS | MG RSS | RSS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four regional inputs | 52.6 | 18.645 | 2.82× | 548.47 | 359.63 | -34.4% |
| 64 samples, 96 intervals | 126.71 | 33.195 | 3.82× | 1331.66 | 650.84 | -51.1% |
| Synthetic CRAM, 256 loci | 6.698 | 2.304 | 2.91× | 13.14 | 21.16 | +61.0% |

## Result agreement and limits

Decompressed VCFs matched byte for byte, including the original headers and record order. The joint test produced 94 records. Peak RSS rose on the small synthetic workload. The upstream release lacks checkpoint support, so these figures do not measure resume performance.

## Quick start

Run these commands in an environment with the [upstream prerequisites](https://github.com/MikeGong1/MGHipSTR/blob/12e989be4a8f9ab59f0c4c5da3784b82018cac82/README.md). Replace example paths with your own.

```bash
git clone --branch mg-optimized https://github.com/MikeGong1/MGHipSTR.git
cd MGHipSTR
make HipSTR
./HipSTR --help
```

[Build and usage notes](MG.md) · [Source changes](https://github.com/MikeGong1/MGHipSTR/compare/12e989be4a8f9ab59f0c4c5da3784b82018cac82...c558335fa3287aa2a06784253dd0844d9b9f5b27)

## License

The program and its derivative code remain under the [GNU GPL v2](LICENSE). The separate MITNC terms cover only the independently written MG documentation and benchmark commentary. They impose no additional condition on the GPL program. See [MIT + NO CLAUDE (MITNC-1.0)](LICENSE-MG.txt) for the exclusion and its scope.

## Citation

Please cite the original method and identify the software revision used in your analysis. For this MG source snapshot, cite [MikeGong1, MGHipSTR (2026), c558335fa328](https://github.com/MikeGong1/MGHipSTR/tree/c558335fa3287aa2a06784253dd0844d9b9f5b27). [CITATION.cff](CITATION.cff) contains the software citation.

- [Willems et al. Genome-wide profiling of heritable and de novo STR variations. Nature Methods, 2017](https://doi.org/10.1038/nmeth.4267)
