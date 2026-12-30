# MGHipSTR

Single-core comparison with HipSTR 0.7.

| Workload | Speedup | Peak RSS vs. baseline |
| --- | ---: | ---: |
| Four regional inputs | 2.82× | 34.4% lower |
| 64 samples, 96 intervals | 3.82× | 51.1% lower |
| Synthetic CRAM, 256 loci | 2.91× | 61.0% higher |

Decompressed VCFs matched byte for byte, including headers.
