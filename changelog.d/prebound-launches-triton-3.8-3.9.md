### The launch shortcut also covers Triton 3.8 and 3.9, and an unknown Triton is named once

The training kernels skip Triton's per-call argument binding, but only on Triton releases whose launch code was read. That list stopped at 3.7, so an install with a newer Triton (3.8 beside
torch 2.14, 3.9 beside torch 2.15 and 2.16) ran without the shortcut and without a word: the same results, a little slower.

- 3.8 and 3.9 are on the list. 3.8 launches as 3.7 does; 3.9 adds one compile setting (`fpsan_homomorphic_casts`) to every launch, and the shortcut's key now carries it.
- A Triton that is not on the list gets one warning when the kernels are imported. That includes 3.5, which torch 2.9 installs. `GNF4_TRITON_PREBIND=0` turns the shortcut off, and the
  warning with it.
- Tested without a card under Triton 3.4.0, 3.8.0 and 3.9.0: for all four training kernels both ways hand the launcher the same compiled kernel, grid, stream and arguments. The bit-for-bit
  tests on a card have not run under 3.8 or 3.9, and no time was measured there.
