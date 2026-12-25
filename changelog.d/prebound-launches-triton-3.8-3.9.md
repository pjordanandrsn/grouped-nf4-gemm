### Prebound launches also under Triton 3.8 and 3.9

The training kernels skip Triton's per-call argument binding, but only on Triton releases whose launch code was read. That list stopped at 3.7, so an install that takes the newest Triton
ran without the shortcut: the same results, a little slower. 3.8 and 3.9 are now on the list. 3.8 launches as 3.7 does; 3.9 adds one compile setting (`fpsan_homomorphic_casts`) to every
launch, and the shortcut's key now carries it. `GNF4_TRITON_PREBIND=0` still turns the shortcut off.
