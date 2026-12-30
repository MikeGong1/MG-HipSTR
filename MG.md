# MG-HipSTR

Optimize read decoding, alignment and stutter calculations

The CPU kernels are in src/cpu_kernels.h. The default source uses the bundled reader interface. Optional patches for HTSlib 1.25 are in scripts/cpu/dependencies. Apply hts125.patch to HipSTR and nm.patch to a separate HTSlib source tree for the alternate reader.

Base revision `12e989be4a8f9ab59f0c4c5da3784b82018cac82`

The bundled CRAM decoder uses libdeflate when built with HAVE_LIBDEFLATE and linked with -ldeflate. The optional scripts/cpu/dependencies/cram19.patch targets the bundled reader and applies from this repository root.
