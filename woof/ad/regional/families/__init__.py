#: NVRTC options every regional derivative module (tangent-linear and adjoint) is compiled with: no multiply-add
#: contraction, in fast mode too (woof.numerics keeps --fmad=false for a unit carrying the marker; the forecast's
#: own kernels never carry it).  Contracted, a tangent-linear (ad::Dual) fuses a*b+c that its adjoint's tape
#: (ad::RevVar) evaluates as two roundings, so the two sides linearised about different primals: on one storm32
#: step 23,021 of 2,863,104 primal words differed on an RTX 4090 (sfclay_column 19,912; noah_column 853, one array's
#: words by up to 69% of its largest value) and 2,436 to 2,530 on an RTX 5070 Ti, under CUDA
#: 12.9 and 13.4 alike.  Without contraction none differ; every kernel's dot test still holds.  Each compile site
#: spells the two options out (the compile-site inventory, tools/ftz_receipt/route_inventory.py, reads literal
#: tuples); tests/test_ad_regional_options.py holds every site to this tuple.
NO_CONTRACTION = ("--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1")
