#!/bin/bash

# License: BSD 3-Clause

set -xe

UNAMESTR=`uname`


# Install a recent version of clang and libomp if needed
# Only applicable to linux jobs
if [[ "$CC_OUTER_LOOP" == "clang-18" ]] || \
   [[ "$CC_INNER_LOOP" == "clang-18" ]] || \
   [[ "$BLIS_CC" == "clang-18" ]]
then
    wget https://apt.llvm.org/llvm.sh
    chmod +x llvm.sh
    sudo ./llvm.sh 18
    sudo apt-get install libomp-dev
fi


if [[ -n "${PIXI_ENVIRONMENT_NAME}" ]]; then
    # Packages come from the locked pixi environment. These steps are the
    # pieces that are not conda/pip packages: Homebrew OpenMP, BLIS,
    # FlexiBLAS, and the nightly wheels.
    if [[ "$UNAMESTR" == "Darwin" && "$INSTALL_LIBOMP" == "homebrew" ]]; then
        HOMEBREW_NO_AUTO_UPDATE=1 brew install libomp

        # enable OpenMP support for Apple-clang
        export CC=/usr/bin/clang
        export CPPFLAGS="$CPPFLAGS -Xpreprocessor -fopenmp"
        export CFLAGS="$CFLAGS -I/opt/homebrew/opt/libomp/include"
        export LDFLAGS="$LDFLAGS -Wl,-rpath,/opt/homebrew/opt/libomp/lib -L/opt/homebrew/opt/libomp/lib -lomp"
    fi

    if [[ "$INSTALL_BLAS" == "blis" ]]; then
        source ./continuous_integration/install_blis.sh
    elif [[ "$INSTALL_BLAS" == "flexiblas" ]]; then
        source ./continuous_integration/install_flexiblas.sh
    elif [[ "$PACKAGER" == "pip-dev" ]]; then
        # Nightly wheels are intentionally not locked: this job exists to
        # test the current development versions of numpy and scipy.
        dev_anaconda_url=https://pypi.anaconda.org/scientific-python-nightly-wheels/simple
        python -m pip install --pre --upgrade --timeout=60 --extra-index $dev_anaconda_url numpy scipy
    fi
elif [[ "$PACKAGER" == "ubuntu" ]]; then
    # Remove the ubuntu toolchain PPA that seems to be invalid:
    # https://github.com/scikit-learn/scikit-learn/pull/13934
    sudo add-apt-repository --remove ppa:ubuntu-toolchain-r/test
    sudo apt-get update
    sudo apt-get install python3-scipy python3-virtualenv $APT_BLAS
    python3 -m virtualenv --system-site-packages --python=python3 testenv
    source testenv/bin/activate
    python -m pip install -v -q -r dev-requirements.txt
fi

bash ./continuous_integration/build_test_ext.sh

# Check which BLAS is linked (only available on linux)
if [[ "$UNAMESTR" == "Linux" && "$NO_NUMPY" != "true" ]]; then
    ldd tests/_openmp_test_helper/nested_prange_blas.cpython*.so
fi

python --version
python -c "import sys, sysconfig; print('Py_GIL_DISABLED', sysconfig.get_config_var('Py_GIL_DISABLED')); print('sys._is_gil_enabled', getattr(sys, '_is_gil_enabled', lambda: 'n/a')())"
python -c "import numpy; print(f'numpy {numpy.__version__}')" || echo "no numpy"
python -c "import scipy; print(f'scipy {scipy.__version__}')" || echo "no scipy"

python -m flit install --symlink
