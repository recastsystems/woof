# HX11: standalone New Tiedtke oracle over the pinned MPAS v8.4.2 sources. make -f ntiedtke.mk SRC=... TEST=... replay
FC = gfortran
FFLAGS = -O3 -cpp -DSINGLE_PRECISION -ffree-form -ffree-line-length-none -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations
NT = mpas_kind_types.o ccpp_kind_types.o cu_ntiedtke.o cu_ntiedtke_pre.o cu_ntiedtke_post.o module_cu_ntiedtke.o
mpas_kind_types.o: $(SRC)/mpas_kind_types.F
	$(FC) $(FFLAGS) -c $< -o $@
ccpp_kind_types.o: $(SRC)/ccpp_kind_types.F mpas_kind_types.o
	$(FC) $(FFLAGS) -c $< -o $@
cu_ntiedtke.o: $(SRC)/cu_ntiedtke.F90 ccpp_kind_types.o
	$(FC) $(FFLAGS) -c $< -o $@
cu_ntiedtke_pre.o: $(SRC)/cu_ntiedtke_pre.F ccpp_kind_types.o
	$(FC) $(FFLAGS) -c $< -o $@
cu_ntiedtke_post.o: $(SRC)/cu_ntiedtke_post.F ccpp_kind_types.o
	$(FC) $(FFLAGS) -c $< -o $@
module_cu_ntiedtke.o: $(SRC)/module_cu_ntiedtke.F cu_ntiedtke.o cu_ntiedtke_pre.o cu_ntiedtke_post.o
	$(FC) $(FFLAGS) -c $< -o $@
cases.o: $(TEST)/cases.F90 ccpp_kind_types.o
	$(FC) $(FFLAGS) -c $< -o $@
replay.o: $(TEST)/replay.F90 module_cu_ntiedtke.o cases.o
	$(FC) $(FFLAGS) -c $< -o $@
replay: $(NT) cases.o replay.o
	$(FC) $(FFLAGS) $^ -o $@
