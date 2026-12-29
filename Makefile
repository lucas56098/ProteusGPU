# Builds Proteus given a config file and the SYSTYPE environment variable, which names the machine (e.g. export
# SYSTYPE=MPCDF in ~/.bashrc, or SYSTYPE=MPCDF make). Without SYSTYPE, the build uses the default block below.
#
#   make           the executable
#   make test      builds and runs the test program of every module
#   make check     checks the includes against the module table, and the format of every file
#   make format    formats every file with clang-format
#   make clean     removes the build folder and the executable
#
# CONFIG, BUILD_DIR and EXEC can be set on the command line, e.g. make CONFIG=setups/sod/config.toml. Without CONFIG,
# the build uses the defaults set in config_template.toml

CONFIG    ?= config_template.toml
BUILD_DIR ?= build
EXEC      ?= Proteus

MAKEFLAGS += -j

# the compile-time options from the [build] and [options] sections of config.toml, as macros e.g. "DIM=2 USE_OPENMP".
# config_options.py writes them into config_options.h in the build folder (updated only when these options change)
OPTIONS_HEADER := $(BUILD_DIR)/config_options.h
# every goal but clean, check and format compiles, and needs the options and the SYSTYPE
BUILDS := $(if $(MAKECMDGOALS),$(filter-out clean check format,$(MAKECMDGOALS)),all)
ifneq ($(BUILDS),)
    # a failure shows as the word CONFIG_FAILED, not .SHELLSTATUS, which make before 4.2 (macOS: 3.81) does not have
    SWITCHES := $(shell python3 src/config/config_options.py $(CONFIG) $(BUILD_DIR) || echo CONFIG_FAILED)
    ifneq ($(filter CONFIG_FAILED,$(SWITCHES)),)
        $(error the compile-time options in $(CONFIG) are not valid, see above)
    endif
endif
is_on = $(filter $(1),$(SWITCHES))

# ==========================================================
# machine-specific compiler and library setup
# ==========================================================

SYSTYPE ?= default

# default, without a SYSTYPE: g++ and mpicxx from the PATH, the GPU of this machine, and HDF5 under HDF5_HOME if set,
# otherwise on the compiler's default paths
ifeq ($(SYSTYPE),default)
    HOST_CXX              := g++
    MPI_CXX               := mpicxx
    GPU_ARCH              := native
    HDF5_SERIAL_INCLUDE   := $(if $(HDF5_HOME),-I$(HDF5_HOME)/include)
    HDF5_SERIAL_LIBRARY   := $(if $(HDF5_HOME),-L$(HDF5_HOME)/lib -L$(HDF5_HOME)/lib64) -lhdf5
    HDF5_PARALLEL_INCLUDE := $(HDF5_SERIAL_INCLUDE)
    HDF5_PARALLEL_LIBRARY := $(HDF5_SERIAL_LIBRARY)
endif

# Ubuntu Machine
ifeq ($(SYSTYPE),Ubuntu)
    HOST_CXX              := g++
    MPI_CXX               := mpicxx
    GPU_ARCH              := sm_89
    HDF5_SERIAL_INCLUDE   := -I/usr/include/hdf5/serial
    HDF5_SERIAL_LIBRARY   := -L/usr/lib/x86_64-linux-gnu/hdf5/serial -lhdf5
    HDF5_PARALLEL_INCLUDE := -I/usr/include/hdf5/openmpi
    HDF5_PARALLEL_LIBRARY := -L/usr/lib/x86_64-linux-gnu/hdf5/openmpi -lhdf5
endif

# Jupiter BOOSTER (JSC): 4xGH200 chips per node (sm_90)
#       module load GCC ParaStationMPI CUDA HDF5 (has GPU aware MPI + parallel HDF5)
ifeq ($(SYSTYPE),JUPITER)
    HOST_CXX              := g++
    MPI_CXX               := mpicxx
    GPU_ARCH              := sm_90
    HDF5_SERIAL_INCLUDE   := -I$(EBROOTHDF5)/include
    HDF5_SERIAL_LIBRARY   := -L$(EBROOTHDF5)/lib -lhdf5
    HDF5_PARALLEL_INCLUDE := -I$(EBROOTHDF5)/include
    HDF5_PARALLEL_LIBRARY := -L$(EBROOTHDF5)/lib -lhdf5
endif

# macOS: CPU only, with g++-15 as apple clang has no OpenMP
#       brew install hdf5 (and hdf5-mpi for USE_MPI, its serial keg stays in the Cellar when unlinked)
ifeq ($(SYSTYPE),macOS)
    HOST_CXX              := g++-15
    MPI_CXX               := mpicxx
    GPU_ARCH              :=
    HDF5_SERIAL_PREFIX    := $(shell test -d /opt/homebrew/opt/hdf5 && echo /opt/homebrew/opt/hdf5 || ls -d /opt/homebrew/Cellar/hdf5/*/ 2>/dev/null | head -n1)
    HDF5_SERIAL_INCLUDE   := -I$(HDF5_SERIAL_PREFIX)/include
    HDF5_SERIAL_LIBRARY   := -L$(HDF5_SERIAL_PREFIX)/lib -lhdf5
    HDF5_PARALLEL_INCLUDE := -I/opt/homebrew/opt/hdf5-mpi/include
    HDF5_PARALLEL_LIBRARY := -L/opt/homebrew/opt/hdf5-mpi/lib -lhdf5
endif

# MPCDF and BinAC2 (A100)
#       VERA: module load gcc/15 hdf5-mpi/1.12.2 cuda/13.0
#       BinAC2: module load compiler/gnu/14.2 lib/hdf5/1.12-gnu-14.2 devel/cuda/13.0
ifeq ($(SYSTYPE),MPCDF)
    HOST_CXX              := g++
    MPI_CXX               := mpicxx
    GPU_ARCH              := sm_80
    HDF5_SERIAL_INCLUDE   := -I$(HDF5_HOME)/include
    HDF5_SERIAL_LIBRARY   := -L$(HDF5_HOME)/lib -lhdf5
    HDF5_PARALLEL_INCLUDE := -I$(HDF5_HOME)/include
    HDF5_PARALLEL_LIBRARY := -L$(HDF5_HOME)/lib -lhdf5
endif

# JUWELS Booster (A100)
#       module load GCC/14.3.0 ParaStationMPI/5.13.0-1 CUDA/13 HDF5/1.14.6 (has GPU aware MPI)
#       without GPU aware MPI: module swap MPI-settings/CUDA MPI-settings/UCX
ifeq ($(SYSTYPE),JUWELS)
    HOST_CXX              := g++
    MPI_CXX               := mpicxx
    GPU_ARCH              := sm_80
    HDF5_SERIAL_INCLUDE   := -I$(EBROOTHDF5)/include
    HDF5_SERIAL_LIBRARY   := -L$(EBROOTHDF5)/lib -lhdf5
    HDF5_PARALLEL_INCLUDE := -I$(EBROOTHDF5)/include
    HDF5_PARALLEL_LIBRARY := -L$(EBROOTHDF5)/lib -lhdf5
endif

# HoreKa FTP (GH200)
#       module load HDF5/1.14.5-gompi-2024a OpenMPI/5.0.3-NVHPC-24.9-CUDA-12.6.0 (has GPU aware MPI)
ifeq ($(SYSTYPE),HorekaGH200)
    HOST_CXX              := g++
    MPI_CXX               := mpicxx
    GPU_ARCH              := sm_90
    HDF5_SERIAL_INCLUDE   := -I$(EBROOTHDF5)/include
    HDF5_SERIAL_LIBRARY   := -L$(EBROOTHDF5)/lib -lhdf5
    HDF5_PARALLEL_INCLUDE := -I$(EBROOTHDF5)/include
    HDF5_PARALLEL_LIBRARY := -L$(EBROOTHDF5)/lib -lhdf5
endif

# HoreKa2 (H100/H200, x64 login nodes)
#       module load nvidia-compilers/25.9-CUDA-12.9.1 HDF5/1.14.6-NVHPC-25.9-CUDA-12.9.1 
ifeq ($(SYSTYPE),Horeka)
    HOST_CXX              := g++
    MPI_CXX               := mpicxx
    GPU_ARCH              := sm_90
    HDF5_SERIAL_INCLUDE   := -I$(EBROOTHDF5)/include
    HDF5_SERIAL_LIBRARY   := -L$(EBROOTHDF5)/lib -lhdf5
    HDF5_PARALLEL_INCLUDE := -I$(EBROOTHDF5)/include
    HDF5_PARALLEL_LIBRARY := -L$(EBROOTHDF5)/lib -lhdf5
endif

# HoreKa2 Jade (GB200, arm login nodes)
#       module load nvidia-compilers/25.9-CUDA-12.9.1 HDF5/1.14.6-NVHPC-25.9-CUDA-12.9.1
#       module load GCCcore/15.2.0 NVHPC/26.9-CUDA-13.3.0
ifeq ($(SYSTYPE),Horeka2)
    HOST_CXX              := g++
    MPI_CXX               := mpicxx
    GPU_ARCH              := sm_100f
    HDF5_SERIAL_INCLUDE   := -I$(HDF5_HOME)/include
    HDF5_SERIAL_LIBRARY   := -L$(HDF5_HOME)/lib64 -lhdf5
    HDF5_PARALLEL_INCLUDE := -I$(HDF5_HOME)/include
    HDF5_PARALLEL_LIBRARY := -L$(HDF5_HOME)/lib64 -lhdf5
endif

#########################################
# INCLUDE YOUR SYSTYPE HERE
#
#   ifeq ($(SYSTYPE),YourSystype)
#       HOST_CXX              :=
#       MPI_CXX               :=
#       GPU_ARCH              :=
#       HDF5_SERIAL_INCLUDE   :=
#       HDF5_SERIAL_LIBRARY   :=
#       HDF5_PARALLEL_INCLUDE :=
#       HDF5_PARALLEL_LIBRARY :=
#   endif
#
#########################################

ifneq ($(BUILDS),)
ifeq ($(HOST_CXX),)
    $(error Unknown SYSTYPE "$(SYSTYPE)". Add a block for it to the Makefile)
endif
endif


# ==========================================================
# compiler and flags
# ==========================================================

# with MPI the host compiler is called through the MPI wrapper, and HDF5 is the parallel one
ifneq ($(call is_on,USE_MPI),)
    HOST := $(MPI_CXX)
    export OMPI_CXX  := $(HOST_CXX)
    export MPICH_CXX := $(HOST_CXX)
    HDF5_INCLUDE := $(HDF5_PARALLEL_INCLUDE)
    HDF5_LIBRARY := $(HDF5_PARALLEL_LIBRARY)
else
    HOST := $(HOST_CXX)
    HDF5_INCLUDE := $(HDF5_SERIAL_INCLUDE)
    HDF5_LIBRARY := $(HDF5_SERIAL_LIBRARY)
endif

# the same arithmetic on CPU and GPU; on the host: no contraction into fused multiply-add
HOST_FLAGS := -O3 -Wall -Wextra -Werror -ffp-contract=off
ifneq ($(call is_on,USE_OPENMP),)
    HOST_FLAGS += -fopenmp
endif

# on the GPU: no fused multiply-add, exact division and square root, no flushing of tiny numbers to zero; with
# CUDA_FAST_MATH all of these for speed. The host compiler reads .cu files as C++ only when told so with -x c++.
ifneq ($(call is_on,CUDA_FAST_MATH),)
    ifeq ($(call is_on,CUDA),)
        $(error CONFIG: cuda_fast_math needs cuda)
    endif
    GPU_MATH := --fmad=true --prec-div=false --prec-sqrt=false --ftz=true
else
    GPU_MATH := --fmad=false --prec-div=true --prec-sqrt=true --ftz=false
endif
ifneq ($(call is_on,CUDA),)
    CXX         := nvcc
    GPU_FLAGS   := -arch=$(GPU_ARCH) -ccbin $(HOST) $(GPU_MATH) -lineinfo -g #-G (i.e. -O0)
    CXXFLAGS    := -std=c++17 $(GPU_FLAGS) --extended-lambda -Werror all-warnings $(addprefix -Xcompiler ,$(HOST_FLAGS))
    LDFLAGS     := $(GPU_FLAGS) $(addprefix -Xcompiler ,$(HOST_FLAGS))
    SOURCE_LANG :=
else
    CXX         := $(HOST)
    CXXFLAGS    := -std=c++17 $(HOST_FLAGS)
    LDFLAGS     := $(HOST_FLAGS)
    SOURCE_LANG := -x c++
endif

# compiles one .cu file into an object, with the options header ahead of it, and lists the headers it includes in a
# .d file next to it
COMPILE = $(CXX) $(CXXFLAGS) -include $(OPTIONS_HEADER) $(DEFINES) -Isrc $(HDF5_INCLUDE) -MMD -MP -MF $(@:.o=.d)

# sources: every .cu file in src/, one object each
SOURCES := $(shell find src -name '*.cu')
OBJECTS := $(patsubst src/%.cu,$(BUILD_DIR)/%.o,$(SOURCES))

# tests: one program test_<module> per file tests/unit/test_<module>.cu
TEST_PROGRAMS := $(patsubst tests/unit/%.cu,$(BUILD_DIR)/tests/%,$(sort $(wildcard tests/unit/test_*.cu)))
TEST_OBJECTS  := $(patsubst tests/%.cu,$(BUILD_DIR)/tests/%.o,$(wildcard tests/unit/*.cu))
TEST_SHARED   := $(BUILD_DIR)/tests/unit/main.o $(filter-out $(BUILD_DIR)/main.o,$(OBJECTS))

# to check includes against module table, and clang-format
CLANG_FORMAT ?= clang-format
FORMATTED    := $(filter-out tests/unit/doctest.h,$(shell find src tests -name '*.cu' -o -name '*.h'))

# ==========================================================
# targets
# ==========================================================

.PHONY: all test check format clean FORCE

all: $(EXEC)

$(EXEC): $(OBJECTS)
	$(CXX) $(LDFLAGS) $^ $(HDF5_LIBRARY) -o $@
	@echo "Built $(EXEC) on $(SYSTYPE) with: $(SWITCHES)"

test: $(TEST_PROGRAMS)
	@for program in $^; do echo "== $$program"; $$program || exit 1; done

# one test program: its test file, the test main, and the code
$(TEST_PROGRAMS): $(BUILD_DIR)/tests/test_%: $(BUILD_DIR)/tests/unit/test_%.o $(TEST_SHARED)
	$(CXX) $(LDFLAGS) $^ $(HDF5_LIBRARY) -o $@

# the check of src/ must pass
check:
	python3 tests/util/check_dependencies.py src
	python3 tests/util/check_dependencies.py --self-test
	python3 src/config/config_options.py --check

	$(CLANG_FORMAT) --dry-run --Werror $(FORMATTED)
	@echo "format check: every file is formatted"

	@version=$$(sed -n 's/.*VERSION = "\(.*\)";/\1/p' src/setup/setup.h); \
	grep -q "badge/version-$$version-" README.md || \
	{ echo "version check: the README badge does not show $$version of src/setup/setup.h"; exit 1; };

format:
	$(CLANG_FORMAT) -i $(FORMATTED)

# the format-check pre-commit hook in .githooks, set once per clone
ifneq ($(shell git rev-parse --is-inside-work-tree 2>/dev/null),)
    ifeq ($(shell git config --get core.hooksPath),)
        $(shell git config core.hooksPath .githooks)
        $(info git: set core.hooksPath to .githooks, its pre-commit hook checks the format of staged files)
    endif
endif

# the commit in the hello message; only Makefile and src count as changes. setup.o is built again when it changes
GIT_PATHS  := Makefile src
GIT_HASH   := $(shell git rev-parse --short HEAD 2>/dev/null)
GIT_DIRTY  := $(shell { ! git diff-index --quiet HEAD -- $(GIT_PATHS) 2>/dev/null || [ -n "$$(git ls-files --others --exclude-standard -- src 2>/dev/null)" ]; } && echo -dirty)
GIT_COMMIT := $(if $(GIT_HASH),$(GIT_HASH)$(GIT_DIRTY),unknown)
$(BUILD_DIR)/setup/setup.o: DEFINES += '-DGIT_COMMIT="$(GIT_COMMIT)"'
ifneq ($(GIT_DIRTY),)
    GIT_DIFFSTAT := $(shell { git diff HEAD --numstat -- $(GIT_PATHS) 2>/dev/null; git ls-files --others --exclude-standard -- src 2>/dev/null | while IFS= read -r f; do printf "%d\t0\n" "$$(wc -l < "$$f")"; done; } | awk '{a+=$$1; d+=$$2} END {printf "+%d -%d", a+0, d+0}')
    $(BUILD_DIR)/setup/setup.o: DEFINES += '-DGIT_DIFFSTAT="$(GIT_DIFFSTAT)"'
endif

$(BUILD_DIR)/setup/setup.o: $(BUILD_DIR)/commit_of_build
$(BUILD_DIR)/commit_of_build: FORCE
	@mkdir -p $(dir $@)
	@echo '$(GIT_COMMIT) $(GIT_DIFFSTAT)' | cmp -s - $@ || echo '$(GIT_COMMIT) $(GIT_DIFFSTAT)' > $@

FORCE:

$(BUILD_DIR)/%.o: src/%.cu $(OPTIONS_HEADER) Makefile
	@mkdir -p $(dir $@)
	$(COMPILE) $(SOURCE_LANG) -c $< -o $@

$(BUILD_DIR)/tests/%.o: tests/%.cu $(OPTIONS_HEADER) Makefile
	@mkdir -p $(dir $@)
	$(COMPILE) -Itests/unit $(SOURCE_LANG) -c $< -o $@

-include $(OBJECTS:.o=.d) $(TEST_OBJECTS:.o=.d)

clean:
	rm -rf $(BUILD_DIR) $(EXEC)
