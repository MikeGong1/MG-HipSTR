# MG-HipSTR

Single-core comparison with HipSTR 0.7.

| Workload | Speedup | Peak RSS vs. baseline |
| --- | ---: | ---: |
| Four regional inputs | 2.82× | 34.4% lower |
| 64 samples, 96 intervals | 3.82× | 51.1% lower |
| Synthetic CRAM, 256 loci | 2.91× | 61.0% higher |

Decompressed VCFs matched byte for byte, including headers.

## Quick start

Download the Linux x86-64 archive and its SHA-256 file from [v1.0.0](https://github.com/MikeGong1/MG-HipSTR/releases/tag/v1.0.0). Run these commands in the download directory, replacing the example inputs with your own.

```bash
sha256sum -c MG-HipSTR-v1.0.0-linux-x86_64.tar.gz.sha256
tar -xzf MG-HipSTR-v1.0.0-linux-x86_64.tar.gz
export PATH="$PWD/MG-HipSTR-v1.0.0-linux-x86_64/bin:$PATH"
HipSTR --bams input.bam --fasta ref.fa --regions regions.bed --str-vcf calls.vcf.gz
```

Use indexed BAM and FASTA files and a HipSTR region table. [Upstream documentation](https://github.com/tfwillems/HipSTR).

## Citation and license

Cite [MikeGong1, MG-HipSTR v1.0.0](https://github.com/MikeGong1/MG-HipSTR/releases/tag/v1.0.0) and the original research listed in [CITATION.cff](CITATION.cff).

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE-MG.txt) covers the independent MG documentation and benchmark commentary. Program code remains under [GPL v2](LICENSE).
