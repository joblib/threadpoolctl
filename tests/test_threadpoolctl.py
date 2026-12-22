from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from threading import Event, Lock, Thread, current_thread

import pytest

import threadpoolctl
from threadpoolctl import (
    _ALL_PREFIXES,
    _ALL_USER_APIS,
    CONTROLLING_THREAD_OWNERSHIP,
    LibController,
    OpenBLASController,
    ThreadpoolController,
    _determine_thread_limit_scope,
    _ThreadpoolLimiter,
    get_cached_controller,
    reset_cached_controller,
    threadpool_info,
    threadpool_limits,
)

from .utils import (
    check_nested_prange_blas,
    cython_extensions_compiled,
    get_openblas_dll_path,
    libopenblas_paths,
    load_rocm_openblas,
    make_long_windows_path,
    scipy,
    select,
    threadpool_info_from_subprocess,
)


def is_old_openblas(lib_controller):
    # Possible bug in getting maximum number of threads with OpenBLAS < 0.2.16
    # and OpenBLAS does not expose its version before 0.3.4.
    return lib_controller.internal_api == "openblas" and lib_controller.version is None


def skip_if_openblas_openmp():
    """Helper to skip tests with side effects when OpenBLAS has the OpenMP
    threading layer.
    """
    if any(
        lib_controller.internal_api == "openblas"
        and lib_controller.threading_layer == "openmp"
        for lib_controller in ThreadpoolController().lib_controllers
    ):
        pytest.skip(
            "Setting a limit on OpenBLAS when using the OpenMP threading layer also "
            "impact the OpenMP library. They can't be controlled independently."
        )


def effective_num_threads(nthreads, max_threads):
    if nthreads is None or nthreads > max_threads:
        return max_threads
    return nthreads


def test_threadpool_info():
    # Check consistency between threadpool_info and ThreadpoolController
    function_info = threadpool_info()
    object_info = ThreadpoolController().lib_controllers

    for lib_info, lib_controller in zip(function_info, object_info):
        assert lib_info == lib_controller.info()


def test_threadpool_controller_info():
    # Check that all keys expected for the private api are in the dicts
    # returned by the `info` methods
    controller = ThreadpoolController()

    assert threadpool_info() == [
        lib_controller.info() for lib_controller in controller.lib_controllers
    ]
    assert controller.info() == [
        lib_controller.info() for lib_controller in controller.lib_controllers
    ]

    for lib_controller_dict in controller.info():
        assert "user_api" in lib_controller_dict
        assert "internal_api" in lib_controller_dict
        assert "prefix" in lib_controller_dict
        assert "filepath" in lib_controller_dict
        assert "version" in lib_controller_dict
        assert "num_threads" in lib_controller_dict

        if lib_controller_dict["internal_api"] in ("mkl", "blis", "openblas"):
            assert "threading_layer" in lib_controller_dict


def test_controller_info_actualized():
    # Check that the num_threads attribute reflects the actual state of the threadpools
    controller = ThreadpoolController()
    original_info = controller.info()

    with threadpool_limits(limits=1):
        assert all(
            lib_controller.num_threads == 1
            for lib_controller in controller.lib_controllers
        )

    assert controller.info() == original_info


@pytest.mark.parametrize(
    "kwargs",
    [
        {"user_api": "blas"},
        {"prefix": "libgomp"},
        {"internal_api": "openblas", "prefix": "libomp"},
        {"prefix": ["libgomp", "libomp", "libiomp"]},
    ],
)
def test_threadpool_controller_select(kwargs):
    # Check the behior of the select method of ThreadpoolController
    controller = ThreadpoolController().select(**kwargs)
    if not controller:
        pytest.skip(f"Requires at least one of {list(kwargs.values())}.")

    for lib_controller in controller.lib_controllers:
        assert any(
            getattr(lib_controller, key) in (val if isinstance(val, list) else [val])
            for key, val in kwargs.items()
        )


@pytest.mark.parametrize(
    "to_structure",
    [
        lambda filepath, limit: [{"filepath": filepath, "num_threads": limit}],
        lambda filepath, limit: {filepath: limit},
    ],
)
@pytest.mark.parametrize("limit", [1, 3])
def test_threadpool_limits_by_filepath(to_structure, limit):
    controller = ThreadpoolController()
    original_info = controller.info()

    for lib_controller in controller.lib_controllers:
        with threadpool_limits(limits=to_structure(lib_controller.filepath, limit)):
            # threadpool_limits only sets an upper bound on the number of
            # threads.
            assert 0 < lib_controller.num_threads <= limit

        assert ThreadpoolController().info() == original_info


@pytest.mark.skipif(scipy is None, reason="need numpy and scipy")
def test_threadpool_limits_prioritizes_filepath_over_prefix():
    controller = ThreadpoolController()
    openblases = controller.select(internal_api="openblas").lib_controllers
    if len(openblases) < 2 or len({ob.prefix for ob in openblases}) == len(openblases):
        pytest.skip("Need two OpenBLASes with same prefix")

    with controller.limit(limits={openblases[0].filepath: 1, openblases[1].prefix: 3}):
        assert 0 <= openblases[0].get_num_threads() <= 1
        assert 0 <= openblases[1].get_num_threads() <= 3


@pytest.mark.parametrize("prefix", _ALL_PREFIXES)
@pytest.mark.parametrize("limit", [1, 3])
def test_threadpool_limits_by_prefix(prefix, limit):
    # Check that the maximum number of threads can be set by prefix
    if prefix == "librocm-openblas":
        load_rocm_openblas()
    controller = ThreadpoolController()
    original_info = controller.info()

    controller_matching_prefix = controller.select(prefix=prefix)
    if not controller_matching_prefix:
        pytest.skip(f"Requires {prefix} runtime")

    with threadpool_limits(limits={prefix: limit}):
        for lib_controller in controller_matching_prefix.lib_controllers:
            if is_old_openblas(lib_controller):
                continue
            # threadpool_limits only sets an upper bound on the number of
            # threads.
            assert 0 < lib_controller.num_threads <= limit
    assert ThreadpoolController().info() == original_info


@pytest.mark.parametrize("user_api", (None, "blas", "openmp"))
@pytest.mark.parametrize("limit", [1, 3])
def test_set_threadpool_limits_by_api(user_api, limit):
    # Check that the maximum number of threads can be set by user_api
    controller = ThreadpoolController()
    original_info = controller.info()

    if user_api is None:
        controller_matching_api = controller
    else:
        controller_matching_api = controller.select(user_api=user_api)
    if not controller_matching_api:
        user_apis = _ALL_USER_APIS if user_api is None else [user_api]
        pytest.skip(f"Requires a library which api is in {user_apis}")

    with threadpool_limits(limits=limit, user_api=user_api):
        for lib_controller in controller_matching_api.lib_controllers:
            if is_old_openblas(lib_controller):
                continue
            # threadpool_limits only sets an upper bound on the number of
            # threads.
            assert 0 < lib_controller.num_threads <= limit

    assert ThreadpoolController().info() == original_info


def test_threadpool_limits_function_with_side_effect():
    # Check that threadpool_limits can be used as a function with
    # side effects instead of a context manager.
    original_info = ThreadpoolController().info()

    threadpool_limits(limits=1)
    try:
        for lib_controller in ThreadpoolController().lib_controllers:
            if is_old_openblas(lib_controller):
                continue
            assert lib_controller.num_threads == 1
    finally:
        # Restore the original limits so that this test does not have any
        # side-effect.
        threadpool_limits(limits=original_info)

    assert ThreadpoolController().info() == original_info


def test_set_threadpool_limits_no_limit():
    # Check that limits=None does nothing.
    original_info = ThreadpoolController().info()

    with threadpool_limits(limits=None):
        assert ThreadpoolController().info() == original_info

    assert ThreadpoolController().info() == original_info


def test_threadpool_limits_manual_restore():
    # Check that threadpool_limits can be used as an object which holds the
    # original state of the threadpools and that can be restored thanks to the
    # dedicated restore_original_limits method
    original_info = ThreadpoolController().info()

    limits = threadpool_limits(limits=1)
    try:
        for lib_controller in ThreadpoolController().lib_controllers:
            if is_old_openblas(lib_controller):
                continue
            assert lib_controller.num_threads == 1
    finally:
        # Restore the original limits so that this test does not have any
        # side-effect.
        limits.restore_original_limits()

    assert ThreadpoolController().info() == original_info


def test_threadpool_controller_limit():
    # Check that using the limit method of ThreadpoolController only impact its
    # library controllers.

    # This is not True for OpenBLAS with the OpenMP threading layer.
    skip_if_openblas_openmp()

    blas_controller = ThreadpoolController().select(user_api="blas")
    original_openmp_info = ThreadpoolController().select(user_api="openmp").info()

    with blas_controller.limit(limits=1):
        blas_controller = ThreadpoolController().select(user_api="blas")
        openmp_info = ThreadpoolController().select(user_api="openmp").info()

        assert all(
            lib_controller.num_threads == 1
            for lib_controller in blas_controller.lib_controllers
        )
        # original_blas_controller contains only blas libraries so no opemp library
        # should be impacted.
        assert openmp_info == original_openmp_info


def test_get_params_for_sequential_blas_under_openmp():
    # Test for the behavior of get_params_for_sequential_blas_under_openmp.
    controller = ThreadpoolController()
    original_info = controller.info()

    params = controller._get_params_for_sequential_blas_under_openmp()

    if any(
        lib_info["internal_api"] == "openblas"
        and lib_info.get("threading_layer") == "openmp"
        for lib_info in original_info
    ):
        assert params["limits"] is None
        assert params["user_api"] is None

        with controller.limit(limits="sequential_blas_under_openmp"):
            assert controller.info() == original_info

    else:
        assert params["limits"] == 1
        assert params["user_api"] == "blas"

        with controller.limit(limits="sequential_blas_under_openmp"):
            assert all(
                lib_info["num_threads"] == 1
                for lib_info in controller.info()
                if lib_info["user_api"] == "blas"
            )


def test_nested_limits():
    # Check that exiting the context manager properly restores the original limits even
    # when nested.
    controller = ThreadpoolController()
    original_info = controller.info()

    if any(info["num_threads"] < 2 for info in original_info):
        pytest.skip("Test requires at least 2 CPUs on host machine")

    def check_num_threads(expected_num_threads):
        assert all(
            lib_controller.num_threads == expected_num_threads
            for lib_controller in ThreadpoolController().lib_controllers
        )

    with controller.limit(limits=1):
        check_num_threads(expected_num_threads=1)

        with controller.limit(limits=2):
            check_num_threads(expected_num_threads=2)

        check_num_threads(expected_num_threads=1)

    assert ThreadpoolController().info() == original_info


def test_threadpool_limits_bad_input():
    # Check that appropriate errors are raised for invalid arguments
    match = re.escape(f"user_api must be either in {_ALL_USER_APIS} or None.")
    with pytest.raises(ValueError, match=match):
        threadpool_limits(limits=1, user_api="wrong")

    with pytest.raises(
        TypeError, match="limits must either be an int, a list, a dict, or"
    ):
        threadpool_limits(limits=(1, 2, 3))


@pytest.mark.skipif(
    not cython_extensions_compiled, reason="Requires cython extensions to be compiled"
)
@pytest.mark.parametrize("num_threads", [1, 2, 4])
def test_openmp_limit_num_threads(num_threads):
    # checks that OpenMP effectively uses the number of threads requested by
    # the context manager
    import tests._openmp_test_helper.openmp_helpers_inner as omp_inner

    check_openmp_num_threads = omp_inner.check_openmp_num_threads

    old_num_threads = check_openmp_num_threads(100)

    with threadpool_limits(limits=num_threads):
        assert check_openmp_num_threads(100) in (num_threads, old_num_threads)
    assert check_openmp_num_threads(100) == old_num_threads


@pytest.mark.skipif(
    not cython_extensions_compiled, reason="Requires cython extensions to be compiled"
)
@pytest.mark.parametrize("nthreads_outer", [None, 1, 2, 4])
def test_openmp_nesting(nthreads_outer):
    # checks that OpenMP effectively uses the number of threads requested by
    # the context manager when nested in an outer OpenMP loop.
    import tests._openmp_test_helper.openmp_helpers_outer as omp_outer

    check_nested_openmp_loops = omp_outer.check_nested_openmp_loops

    # Find which OpenMP lib is used at runtime for inner loop
    inner_info = threadpool_info_from_subprocess(
        "tests._openmp_test_helper.openmp_helpers_inner"
    )
    assert len(inner_info) == 1
    inner_omp = inner_info[0]["prefix"]

    # Find which OpenMP lib is used at runtime for outer loop
    outer_info = threadpool_info_from_subprocess(
        "tests._openmp_test_helper.openmp_helpers_outer"
    )
    if len(outer_info) == 1:
        # Only 1 openmp loaded. It has to be this one.
        outer_omp = outer_info[0]["prefix"]
    else:
        # There are 2 openmp, the one from inner and the one from outer.
        assert len(outer_info) == 2
        # We already know the one from inner. It has to be the other one.
        prefixes = {lib_info["prefix"] for lib_info in outer_info}
        outer_omp = prefixes - {inner_omp}

    outer_num_threads, inner_num_threads = check_nested_openmp_loops(10)
    original_info = ThreadpoolController().info()

    if inner_omp == outer_omp:
        # The OpenMP runtime should be shared by default, meaning that the
        # inner loop should automatically be run serially by the OpenMP runtime
        assert inner_num_threads == 1

    with threadpool_limits(limits=1) as threadpoolctx:
        max_threads = threadpoolctx.get_original_num_threads()["openmp"]
        nthreads = effective_num_threads(nthreads_outer, max_threads)

        # Ask outer loop to run on nthreads threads and inner loop run on 1
        # thread
        outer_num_threads, inner_num_threads = check_nested_openmp_loops(10, nthreads)

    # The state of the original state of all threadpools should have been
    # restored.
    assert ThreadpoolController().info() == original_info

    # The number of threads available in the outer loop should not have been
    # decreased:
    assert outer_num_threads == nthreads

    # The number of threads available in the inner loop should have been
    # set to 1 to avoid oversubscription and preserve performance:
    if inner_omp != outer_omp:  # noqa: SIM102
        if inner_num_threads != 1:
            # XXX: this does not always work when nesting independent openmp
            # implementations. See: https://github.com/jeremiedbb/Nested_OpenMP
            pytest.xfail(
                f"Inner OpenMP num threads was {inner_num_threads} instead of 1"
            )
    assert inner_num_threads == 1


def test_shipped_openblas():
    # checks that OpenBLAS effectively uses the number of threads requested by
    # the context manager
    original_info = ThreadpoolController().info()
    openblas_controller = ThreadpoolController().select(internal_api="openblas")

    with threadpool_limits(1):
        for lib_controller in openblas_controller.lib_controllers:
            assert lib_controller.num_threads == 1

    assert ThreadpoolController().info() == original_info


@pytest.mark.skipif(
    len(libopenblas_paths) < 2, reason="need at least 2 shipped openblas library"
)
def test_multiple_shipped_openblas():
    # This redundant test is meant to make it easier to see if the system
    # has 2 or more active openblas runtimes available just by reading the
    # pytest report (whether or not this test has been skipped).
    test_shipped_openblas()


@pytest.mark.skipif(
    not cython_extensions_compiled, reason="Requires cython extensions to be compiled"
)
@pytest.mark.skipif(
    check_nested_prange_blas is None,
    reason="Requires nested_prange_blas to be compiled",
)
@pytest.mark.parametrize("nthreads_outer", [None, 1, 2, 4])
def test_nested_prange_blas(nthreads_outer):
    # Check that the BLAS uses the number of threads requested by the context manager
    # when nested in an outer OpenMP loop.
    # Remark: this test also works with sequential BLAS only because we limit the
    # number of threads for the BLAS to 1.
    import numpy as np

    skip_if_openblas_openmp()

    original_info = ThreadpoolController().info()

    blas_controller = ThreadpoolController().select(user_api="blas")
    blis_controller = ThreadpoolController().select(internal_api="blis")

    # skip if the BLAS used by numpy is an old openblas. OpenBLAS 0.3.3 and
    # older are known to cause an unrecoverable deadlock at process shutdown
    # time (after pytest has exited).
    # numpy can be linked to BLIS for CBLAS and OpenBLAS for LAPACK. In that
    # case this test will run BLIS gemm so no need to skip.
    if not blis_controller and any(
        is_old_openblas(lib_controller)
        for lib_controller in blas_controller.lib_controllers
    ):
        pytest.skip("Old OpenBLAS: skipping test to avoid deadlock")

    A = np.ones((1000, 10))
    B = np.ones((100, 10))

    with threadpool_limits(limits=1) as threadpoolctx:
        max_threads = threadpoolctx.get_original_num_threads()["openmp"]
        nthreads = effective_num_threads(nthreads_outer, max_threads)

        result = check_nested_prange_blas(A, B, nthreads)
        C, prange_num_threads, inner_info = result

    assert np.allclose(C, np.dot(A, B.T))
    assert prange_num_threads == nthreads

    nested_blas_info = select(inner_info, user_api="blas")
    assert len(nested_blas_info) == len(blas_controller.lib_controllers)
    assert all(lib_info["num_threads"] == 1 for lib_info in nested_blas_info)

    assert ThreadpoolController().info() == original_info


# the method `get_original_num_threads` raises a UserWarning due to different
# num_threads from libraries with the same `user_api`. It will be raised only
# in the CI job with 2 openblas (py38_pip_openblas_gcc_clang). It is expected
# so we can safely filter it.
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("limit", [1, None])
def test_get_original_num_threads(limit):
    # Tests the method get_original_num_threads of the context manager
    with threadpool_limits(limits=2, user_api="blas") as ctx:
        # set different blas num threads to start with (when multiple openblas)
        if len(ctx._controller.select(user_api="blas")) > 1:
            ctx._controller.lib_controllers[0].set_num_threads(1)

        original_info = ThreadpoolController().info()
        with threadpool_limits(limits=limit, user_api="blas") as threadpoolctx:
            original_num_threads = threadpoolctx.get_original_num_threads()

            assert "openmp" not in original_num_threads

            blas_info = select(original_info, user_api="blas")
            if blas_info:
                expected = min(lib_info["num_threads"] for lib_info in blas_info)
                assert original_num_threads["blas"] == expected
            else:
                assert original_num_threads["blas"] is None

            if len(libopenblas_paths) >= 2:
                with pytest.warns(UserWarning, match="Multiple values possible"):
                    threadpoolctx.get_original_num_threads()


def test_mkl_threading_layer():
    # Check that threadpool_info correctly recovers the threading layer used
    # by mkl
    mkl_controller = ThreadpoolController().select(internal_api="mkl")
    expected_layer = os.getenv("MKL_THREADING_LAYER")

    if not (mkl_controller and expected_layer):
        pytest.skip("requires MKL and the environment variable MKL_THREADING_LAYER set")

    actual_layer = mkl_controller.lib_controllers[0].threading_layer
    assert actual_layer == expected_layer.lower()


def test_blis_threading_layer():
    # Check that threadpool_info correctly recovers the threading layer used
    # by blis
    blis_controller = ThreadpoolController().select(internal_api="blis")
    expected_layer = os.getenv("BLIS_ENABLE_THREADING")
    if expected_layer == "no":
        expected_layer = "disabled"

    if not (blis_controller and expected_layer):
        pytest.skip(
            "requires BLIS and the environment variable BLIS_ENABLE_THREADING set"
        )

    actual_layer = blis_controller.lib_controllers[0].threading_layer
    assert actual_layer == expected_layer


@pytest.mark.skipif(
    not cython_extensions_compiled, reason="Requires cython extensions to be compiled"
)
def test_libomp_libiomp_warning(recwarn):
    # Trigger the import of a potentially clang-compiled extension:
    import tests._openmp_test_helper.openmp_helpers_outer  # noqa

    # Trigger the import of numpy to potentially import Intel OpenMP via MKL
    pytest.importorskip("numpy.linalg")

    # Check that a warning is raised when both libomp and libiomp are loaded
    # It should happen in one CI job (pylatest_conda_mkl_clang_gcc).
    controller = ThreadpoolController()
    prefixes = [lib_controller.prefix for lib_controller in controller.lib_controllers]

    if not ("libomp" in prefixes and "libiomp" in prefixes and sys.platform == "linux"):
        pytest.skip("Requires both libomp and libiomp loaded, on Linux")

    assert len(recwarn) == 1
    wm = recwarn[0]
    assert wm.category == RuntimeWarning
    assert "Found Intel" in str(wm.message)
    assert "LLVM" in str(wm.message)
    assert "multiple_openmp.md" in str(wm.message)


def test_command_line_empty_or_system_openmp():
    # When the command line is called without arguments, no library should be
    # detected. The only exception is a system OpenMP library that can be
    # linked to the Python interpreter, for instance via the libb2.so BLAKE2
    # library that can itself be linked to an OpenMP runtime on Gentoo.
    output = subprocess.check_output((sys.executable + " -m threadpoolctl").split())
    results = json.loads(output.decode("utf-8"))
    conda_prefix = os.getenv("CONDA_PREFIX")
    managed_by_conda = conda_prefix and sys.executable.startswith(conda_prefix)
    if not managed_by_conda:  # pragma: no cover
        # When using a Python interpreter that does not come from a conda
        # environment, we should ignore any system OpenMP library.
        results = [r for r in results if r["user_api"] != "openmp"]
    assert results == []


def test_command_line_command_flag():
    pytest.importorskip("numpy")
    output = subprocess.check_output(
        [sys.executable, "-m", "threadpoolctl", "-c", "import numpy"]
    )
    cli_info = json.loads(output.decode("utf-8"))

    this_process_info = threadpool_info(debugging_info=True)
    for lib_info in cli_info:
        assert lib_info in this_process_info


def test_command_line_import_flag():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "threadpoolctl",
            "-i",
            "numpy",
            "scipy.linalg",
            "invalid_package",
            "numpy.invalid_sumodule",
        ],
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    cli_info = json.loads(result.stdout)

    this_process_info = threadpool_info(debugging_info=True)
    for lib_info in cli_info:
        assert lib_info in this_process_info

    warnings = [w.strip() for w in result.stderr.splitlines()]
    assert "WARNING: could not import invalid_package" in warnings
    assert "WARNING: could not import numpy.invalid_sumodule" in warnings
    if scipy is None:
        assert "WARNING: could not import scipy.linalg" in warnings
    else:
        assert "WARNING: could not import scipy.linalg" not in warnings


def test_architecture():
    expected_openblas_architectures = (
        # XXX: add more as needed by CI or developer laptops
        "armv8",
        "barcelona",
        "cooperlake",
        "haswell",
        "neoversen1",
        "prescott",  # see: https://github.com/xianyi/OpenBLAS/pull/3485
        "skylakex",
        "sandybridge",
        "vortex",
        "zen",
    )
    expected_blis_architectures = (
        # XXX: add more as needed by CI or developer laptops
        "skx",
        "haswell",
        "zen3",
        "generic",
        "zen4",
    )
    for lib_info in threadpool_info():
        if lib_info["internal_api"] == "openblas":
            assert lib_info["architecture"].lower() in expected_openblas_architectures
        elif lib_info["internal_api"] == "blis":
            assert lib_info["architecture"].lower() in expected_blis_architectures
        else:
            # Not supported for other libraries
            assert "architecture" not in lib_info


def test_openblas_threading_layer():
    # Check that threadpool_info correctly recovers the threading layer used by openblas
    openblas_controller = ThreadpoolController().select(internal_api="openblas")

    if not (openblas_controller):
        pytest.skip("requires OpenBLAS.")

    expected_openblas_threading_layers = ("openmp", "pthreads", "disabled")

    threading_layer = openblas_controller.lib_controllers[0].threading_layer

    if threading_layer == "unknown":
        # If we never recover an acceptable value for the threading layer, it will be
        # always skipped and caught by check_no_test_always_skipped.
        pytest.skip("Unknown OpenBLAS threading layer.")

    assert threading_layer in expected_openblas_threading_layers


def run_in_thread(f, *args, **kwargs):
    thread = Thread(target=lambda: f(*args, **kwargs))
    thread.start()
    thread.join()
    return thread


def test_openblas_non_openmp_restricted_to_controlling_thread():
    """Only one thread can set number of threads for non-OpenMP OpenBLAS."""
    openblas_controller = ThreadpoolController().select(internal_api="openblas")

    if not (openblas_controller):
        pytest.skip("requires OpenBLAS.")

    for openblas_lib in openblas_controller.lib_controllers:
        if openblas_lib.get_num_threads() > 1:
            if openblas_lib.threading_layer == "openmp":
                check_openblas_openmp_no_controlling_thread(openblas_lib)
            else:
                check_openblas_non_openmp_restricted_to_controlling_thread(openblas_lib)


def check_openblas_openmp_no_controlling_thread(openblas_lib):
    orig_num_threads = openblas_lib.get_num_threads()
    assert orig_num_threads > 1

    # This thread can change num threads:
    openblas_lib.set_num_threads(1)
    assert openblas_lib.get_num_threads() == 1

    # Another thread's attempts change _that_ thread:
    result = []

    def another_thread():
        openblas_lib.set_num_threads(orig_num_threads)
        result.append(openblas_lib.get_num_threads())

    run_in_thread(another_thread)
    assert result[-1] == orig_num_threads

    # This thread is unchanged:
    assert openblas_lib.get_num_threads() == 1


def check_openblas_non_openmp_restricted_to_controlling_thread(openblas_lib):
    orig_num_threads = openblas_lib.get_num_threads()
    assert orig_num_threads > 1

    # This thread can change num threads:
    openblas_lib.set_num_threads(1)
    assert openblas_lib.get_num_threads() == 1
    assert openblas_lib._SHARED_STATE.controlling_thread is current_thread()

    # Another thread's attempts are no-op:
    result = []

    def another_thread():
        openblas_lib.set_num_threads(orig_num_threads)
        result.append(openblas_lib.get_num_threads())

    run_in_thread(another_thread)
    assert result[-1] == 1
    assert openblas_lib.get_num_threads() == 1
    assert openblas_lib._SHARED_STATE.controlling_thread is current_thread()

    # This thread can still make changes:
    openblas_lib.set_num_threads(orig_num_threads)
    assert openblas_lib.get_num_threads() == orig_num_threads
    assert openblas_lib._SHARED_STATE.controlling_thread is current_thread()

    # Another thread clearing the controlling thread has no effect:
    def clear_and_set():
        openblas_lib.clear_controlling_thread()
        openblas_lib.set_num_threads(1)

    run_in_thread(clear_and_set)
    assert openblas_lib.get_num_threads() == orig_num_threads
    assert openblas_lib._SHARED_STATE.controlling_thread is current_thread()

    # The controlling thread can clear, and then another thread can set:
    openblas_lib.clear_controlling_thread()
    worker = run_in_thread(openblas_lib.set_num_threads, 1)
    assert openblas_lib.get_num_threads() == 1
    assert openblas_lib._SHARED_STATE.controlling_thread is worker

    # Dead threads lose control:
    openblas_lib.set_num_threads(orig_num_threads)
    assert openblas_lib.get_num_threads() == orig_num_threads
    assert openblas_lib._SHARED_STATE.controlling_thread is current_thread()

    # Release control:
    openblas_lib.clear_controlling_thread()

    # clear_controlling_thread(force=True) allows any thread to clear:
    was_set, finish = Lock(), Lock()
    was_set.acquire()
    finish.acquire()

    def set_and_exit_after_lock_released():
        openblas_lib.set_num_threads(1)
        was_set.release()
        finish.acquire()

    t = Thread(target=set_and_exit_after_lock_released)
    t.start()
    was_set.acquire()
    assert openblas_lib.get_num_threads() == 1
    assert openblas_lib._SHARED_STATE.controlling_thread is t

    # This thread can't set since it's not the controller:
    openblas_lib.set_num_threads(orig_num_threads)
    assert openblas_lib.get_num_threads() == 1
    assert openblas_lib._SHARED_STATE.controlling_thread is t

    # But when forced clear happens, we can set:
    openblas_lib.clear_controlling_thread(force=True)
    openblas_lib.set_num_threads(orig_num_threads)
    assert openblas_lib.get_num_threads() == orig_num_threads
    assert openblas_lib._SHARED_STATE.controlling_thread is current_thread()

    # Clean up
    finish.release()
    t.join()


def _non_openmp_openblas():
    openblas = ThreadpoolController().select(internal_api="openblas")
    if not openblas:
        pytest.skip("requires OpenBLAS.")
    libs = []
    seen = set()
    for lib in openblas.lib_controllers:
        if lib.threading_layer == "openmp" or lib.filepath in seen:
            continue
        seen.add(lib.filepath)
        libs.append(lib)
    if not libs:
        pytest.skip("require non-OpenMP OpenBLAS.")
    return libs


def _openblas_controlling_thread():
    libs = _non_openmp_openblas()
    return next(lib._SHARED_STATE.controlling_thread for lib in libs)


def _restore_openblas_thread_counts(libs):
    originals = [(lib, lib.get_num_threads()) for lib in libs]

    def restore():
        OpenBLASController.clear_controlling_thread(force=True)
        for lib, orig in originals:
            if orig is not None:
                lib.set_num_threads(orig)
        OpenBLASController.clear_controlling_thread(force=True)

    return restore


def test_openblas_controlling_thread_cleared_on_limiter_context_manager_exit(request):
    libs, orig_limits = _require_resizable_non_openmp_openblas()
    request.addfinalizer(_restore_openblas_thread_counts(libs))

    with threadpool_limits(limits=1):
        assert _openblas_controlling_thread() is current_thread()
        with threadpool_limits(limits=1):
            assert _openblas_controlling_thread() is current_thread()
        assert _openblas_controlling_thread() is current_thread()

    assert _openblas_controlling_thread() is None
    assert [lib.get_num_threads() for lib in libs] == orig_limits


def test_openblas_controlling_thread_cleared_on_decorator_exit_non_recursive(request):
    libs, orig_limits = _require_resizable_non_openmp_openblas()
    request.addfinalizer(_restore_openblas_thread_counts(libs))

    @threadpool_limits.wrap(limits=1)
    def inner():
        assert _openblas_controlling_thread() is current_thread()

    @threadpool_limits.wrap(limits=1)
    def outer():
        assert _openblas_controlling_thread() is current_thread()
        inner()
        assert _openblas_controlling_thread() is current_thread()

    outer()
    assert _openblas_controlling_thread() is None
    assert [lib.get_num_threads() for lib in libs] == orig_limits


def _require_resizable_non_openmp_openblas():
    libs = _non_openmp_openblas()
    orig = [lib.get_num_threads() for lib in libs]
    if not orig or max(orig) < 2:
        pytest.skip("Test requires a non-OpenMP OpenBLAS with at least 2 threads")
    return libs, orig


@pytest.mark.parametrize(
    "make_wrap", [lambda: ThreadpoolController().wrap, lambda: threadpool_limits.wrap]
)
def test_recursive_wrap_releases_the_shared_pool_claim(request, make_wrap):
    # One wrapped function calling itself must keep the limit between the inner
    # return and the outer return, then restore the original count and drop the
    # controlling thread. Another thread can then set the count.
    libs, orig_limits = _require_resizable_non_openmp_openblas()
    request.addfinalizer(_restore_openblas_thread_counts(libs))
    lib = libs[0]

    # To avoid annoying libiomp/omp warning happening at import time.
    wrap = make_wrap()

    def set_in_thread():
        lib.set_num_threads(2)

    @wrap(limits=1, user_api="blas")
    def recurse(depth):
        assert lib.get_num_threads() == 1
        assert _openblas_controlling_thread() is current_thread()

        # This should be no-op since this thread controls OpenBLAS:
        run_in_thread(set_in_thread)

        assert lib.get_num_threads() == 1
        if depth:
            recurse(depth - 1)
            assert lib.get_num_threads() == 1

    recurse(1)
    assert lib.get_num_threads() == orig_limits[0]

    observed = {}

    def other_thread():
        lib.set_num_threads(1)
        observed["threads"] = lib.get_num_threads()
        observed["holder"] = lib._SHARED_STATE.controlling_thread

    assert _openblas_controlling_thread() is None

    worker = run_in_thread(other_thread)
    assert observed["threads"] == 1
    assert observed["holder"] is worker
    assert _openblas_controlling_thread() is worker


def test_recursive_wrap_releases_the_shared_pool_claim_exception(request):
    libs, orig_limits = _require_resizable_non_openmp_openblas()
    request.addfinalizer(_restore_openblas_thread_counts(libs))
    lib = libs[0]

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def recurse(depth):
        assert lib.get_num_threads() == 1
        if depth:
            assert _openblas_controlling_thread() is current_thread()
            recurse(depth - 1)
            assert lib.get_num_threads() == 1
        else:
            raise ZeroDivisionError()

    with pytest.raises(ZeroDivisionError):
        recurse(1)
    assert lib.get_num_threads() == orig_limits[0]
    assert _openblas_controlling_thread() is None


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Relies on glibc being loaded"
)
def test_wrap_notices_new_library():
    """A newly available library is noticed by subsequent wrap() calls."""
    pytest.importorskip("numpy")
    _require_resizable_non_openmp_openblas()

    script = """
import numpy

from threadpoolctl import (
    ThreadpoolController,
    LibController,
    reset_cached_controller,
    register,
    threadpool_limits,
)

fake_sets = []

class FakeController(LibController):
    user_api = "fake"
    internal_api = "fake"
    filename_prefixes = ("libc.",)
    check_symbols = ("printf",)

    def get_num_threads(self):
        if not fake_sets:
            return 2
        else:
            return fake_sets[-1]

    def set_num_threads(self, num_threads):
        fake_sets.append(num_threads)

    def get_version(self):
        return None

blas = ThreadpoolController().select(user_api="blas").lib_controllers[0]
blas.set_num_threads(2)

registered = False

@threadpool_limits.wrap(limits=1)
def wrapped():
    assert blas.get_num_threads() == 1
    global registered
    if not registered:
        registered = True
        register(FakeController)

wrapped()
assert blas.get_num_threads() == 2
assert not fake_sets
wrapped()
assert blas.get_num_threads() == 2
assert fake_sets == [1, 2], fake_sets
"""
    subprocess.check_call([sys.executable, "-c", script])


def test_openblas_controlling_thread_manual_increment_decrement_api(request):
    limiter = ThreadpoolController().limit()
    request.addfinalizer(limiter.restore_original_limits)

    threadpool_limits(limits=1)
    CONTROLLING_THREAD_OWNERSHIP.increment()
    assert _openblas_controlling_thread() is current_thread()
    threadpool_limits(limits=1)
    CONTROLLING_THREAD_OWNERSHIP.increment()
    assert _openblas_controlling_thread() is current_thread()
    CONTROLLING_THREAD_OWNERSHIP.decrement()
    assert _openblas_controlling_thread() is current_thread()
    CONTROLLING_THREAD_OWNERSHIP.decrement()
    assert _openblas_controlling_thread() is None


def test_restore_original_limits_keeps_openblas_controlling_thread(request):
    libs, orig_limits = _require_resizable_non_openmp_openblas()
    request.addfinalizer(_restore_openblas_thread_counts(libs))

    limiter = ThreadpoolController().select(internal_api="openblas").limit(limits=1)
    for lib in libs:
        assert lib.get_num_threads() == 1
        assert lib._SHARED_STATE.controlling_thread is current_thread()

    limiter.restore_original_limits()
    for lib, orig in zip(libs, orig_limits):
        assert lib.get_num_threads() == orig
        assert lib._SHARED_STATE.controlling_thread is current_thread()

    OpenBLASController.clear_controlling_thread()
    for lib in libs:
        assert lib._SHARED_STATE.controlling_thread is None


@pytest.mark.parametrize("user_api", ["openmp", "blas", None])
def test_limit_in_worker_thread_integer(user_api):
    """Python worker thread API should not set limits on shared thread pools."""
    flexiblas_controller = ThreadpoolController().select(internal_api="flexiblas")
    if flexiblas_controller:
        pytest.skip(
            "FlexiBLAS means there are two controllers for same OpenBLAS "
            "(direct + FlexiBLAS) which causes test failures."
        )

    full_controller = ThreadpoolController()
    expected_impact_controller = full_controller.select(user_api=user_api)
    original_limits = expected_impact_controller.info()

    limiter = full_controller.limit_in_worker_thread(limits=1, user_api=user_api)
    assert isinstance(limiter, _ThreadpoolLimiter)
    for lib, info in zip(expected_impact_controller.lib_controllers, original_limits):
        # If this logic ever grows beyond OpenBLAS, this check should be made
        # more general:
        if isinstance(lib, OpenBLASController) and lib.threading_layer != "openmp":
            # Should be unchanged:
            assert lib.get_num_threads() == info["num_threads"]
        else:
            assert lib.get_num_threads() == 1
    limiter.restore_original_limits()
    assert expected_impact_controller.info() == original_limits


@pytest.mark.parametrize("limit", [[], {}, "sequential_blas_under_openmp", None])
def test_limit_in_worker_thread_not_integer(limit):
    """Python worker thread API should not set limits on shared thread pools."""
    controller = ThreadpoolController()
    original_limits = controller.info()

    with pytest.raises(TypeError, match="only int is supported"):
        controller.limit_in_worker_thread(limits=limit)
    assert controller.info() == original_limits


def _race_condition_skip_problem_platforms():
    flexiblas_controller = ThreadpoolController().select(internal_api="flexiblas")

    if sys.platform == "win32":
        pytest.xfail("OpenMP on Windows has its own issues with overlapping setting")
    if flexiblas_controller:
        pytest.skip(
            "FlexiBLAS means there are two controllers for same OpenBLAS "
            "(direct + FlexiBLAS) which causes test failures."
        )


def test_overlapping_context_manager_restores_correctly(request):
    """A thread that failed to set should also not restore."""
    _race_condition_skip_problem_platforms()

    libs, orig_limits = _require_resizable_non_openmp_openblas()
    request.addfinalizer(_restore_openblas_thread_counts(libs))
    openmp = ThreadpoolController().select(user_api="openmp")
    original_openmp_info = openmp.info()

    a_in, b_in, a_out = (Event() for _ in range(3))

    a_limits_correct = []
    b_limits_correct = []

    def A():
        with threadpool_limits(2):
            a_in.set()
            b_in.wait()
        a_limits_correct.append(openmp.info() == original_openmp_info)
        a_out.set()

    def B():
        a_in.wait()
        with threadpool_limits(1):  # snapshot taken while A's limit is active
            b_in.set()
            a_out.wait()
        b_limits_correct.append(openmp.info() == original_openmp_info)

    ts = [Thread(target=A), Thread(target=B)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    assert a_limits_correct == [True]
    assert b_limits_correct == [True]
    assert [lib.get_num_threads() for lib in libs] == orig_limits
    assert openmp.info() == original_openmp_info


def test_overlapping_set_and_restore(request):
    """A thread that failed to set should also not restore."""
    _race_condition_skip_problem_platforms()

    libs, orig_limits = _require_resizable_non_openmp_openblas()
    request.addfinalizer(_restore_openblas_thread_counts(libs))
    openmp = ThreadpoolController().select(user_api="openmp")
    original_openmp_info = openmp.info()

    a_in, b_in, a_out = (Event() for _ in range(3))

    a_limits_correct = []
    b_limits_correct = []

    def A():
        limiter = threadpool_limits(2)
        a_in.set()
        b_in.wait()
        limiter.restore_original_limits()
        a_limits_correct.append(openmp.info() == original_openmp_info)
        a_out.set()

    def B():
        a_in.wait()
        limiter = threadpool_limits(1)  # snapshot taken while A's limit is active
        b_in.set()
        a_out.wait()
        limiter.restore_original_limits()
        b_limits_correct.append(openmp.info() == original_openmp_info)

    ts = [Thread(target=A), Thread(target=B)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    assert a_limits_correct == [True]
    assert b_limits_correct == [True]
    assert [lib.get_num_threads() for lib in libs] == orig_limits
    assert openmp.info() == original_openmp_info


def test_get_current_info_race_condition(request):
    """Test for race condition in multi-threaded OpenBLAS-pthreads usage.

    1. Thread A sets limit L.
    2. Thread B gets limit L in `_ThreadpoolLimiter.__init__`.
    3. Thread A restores to original limit O and releases control.
    4. Thread B continues `__init__`, setting a limit and taking control.
    5. Thread B restores to limit L.
    """
    _race_condition_skip_problem_platforms()

    libs, orig_limits = _require_resizable_non_openmp_openblas()
    request.addfinalizer(_restore_openblas_thread_counts(libs))

    a_in, b_retrieved, a_out = (Event() for _ in range(3))

    def A():
        with threadpool_limits(2):
            a_in.set()
            b_retrieved.wait()
        a_out.set()

    class racy_threadpool_limits(threadpool_limits):
        def _set_threadpool_limits(self):
            # Tell A it can finish up:
            b_retrieved.set()
            # Wait until thread A is finished, so we can take control:
            a_out.wait()
            super()._set_threadpool_limits()

    def B():
        a_in.wait()
        with racy_threadpool_limits(1):
            pass

    ts = [Thread(target=A), Thread(target=B)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    assert [lib.get_num_threads() for lib in libs] == orig_limits


# skip test if not run in a azure pipelines job since it relies on a specific flexiblas
# installation.
@pytest.mark.skipif(
    "GITHUB_ACTIONS" not in os.environ, reason="not running in azure pipelines"
)
def test_flexiblas():
    # Check that threadpool_info correctly recovers the FlexiBLAS backends.
    flexiblas_controller = ThreadpoolController().select(internal_api="flexiblas")

    if not flexiblas_controller:
        pytest.skip("requires FlexiBLAS.")
    flexiblas_controller = flexiblas_controller.lib_controllers[0]

    expected_backends = {"NETLIB", "OPENBLAS_CONDA"}
    expected_backends_loaded = {"OPENBLAS_CONDA"}
    expected_current_backend = "OPENBLAS_CONDA"  # set as default at build time

    flexiblas_backends = flexiblas_controller.available_backends
    flexiblas_backends_loaded = flexiblas_controller.loaded_backends
    current_backend = flexiblas_controller.current_backend

    assert set(flexiblas_backends) == expected_backends
    assert set(flexiblas_backends_loaded) == expected_backends_loaded
    assert current_backend == expected_current_backend


def test_flexiblas_switch_error():
    # Check that an error is raised when trying to switch to an invalid backend.
    flexiblas_controller = ThreadpoolController().select(internal_api="flexiblas")

    if not flexiblas_controller:
        pytest.skip("requires FlexiBLAS.")
    flexiblas_controller = flexiblas_controller.lib_controllers[0]

    with pytest.raises(RuntimeError, match="Failed to load backend"):
        flexiblas_controller.switch_backend("INVALID_BACKEND")


# skip test if not run in a azure pipelines job since it relies on a specific flexiblas
# installation.
@pytest.mark.skipif(
    "GITHUB_ACTIONS" not in os.environ, reason="not running in azure pipelines"
)
def test_flexiblas_switch():
    # Check that the backend can be switched.
    controller = ThreadpoolController()
    fb_controller = controller.select(internal_api="flexiblas")

    if not fb_controller:
        pytest.skip("requires FlexiBLAS.")
    fb_controller = fb_controller.lib_controllers[0]

    # at first mkl is not loaded in the CI jobs where this test runs
    assert len(controller.select(internal_api="mkl").lib_controllers) == 0

    # at first, only "OPENBLAS_CONDA" is loaded
    assert fb_controller.current_backend == "OPENBLAS_CONDA"
    assert fb_controller.loaded_backends == ["OPENBLAS_CONDA"]
    cached_controller = get_cached_controller()

    fb_controller.switch_backend("NETLIB")
    assert fb_controller.current_backend == "NETLIB"
    assert fb_controller.loaded_backends == ["OPENBLAS_CONDA", "NETLIB"]
    # Switching invalidated the cached controller:
    assert get_cached_controller() is not cached_controller

    if sys.platform == "linux":
        mkl_path = f"{os.getenv('CONDA_PREFIX')}/lib/libmkl_rt.so"
        fb_controller.switch_backend(mkl_path)
        assert fb_controller.current_backend == mkl_path
        assert fb_controller.loaded_backends == ["OPENBLAS_CONDA", "NETLIB", mkl_path]
        # switching the backend triggered a new search for loaded shared libs
        assert len(controller.select(internal_api="mkl").lib_controllers) == 1

    # switch back to default to avoid side effects
    fb_controller.switch_backend("OPENBLAS_CONDA")


def test_threadpool_controller_as_decorator():
    # Check that using the decorator can be nested and is restricted to the scope of
    # the decorated function.
    controller = ThreadpoolController()
    original_info = controller.info()

    if any(info["num_threads"] < 2 for info in original_info):
        pytest.skip("Test requires at least 2 CPUs on host machine")
    if not controller.select(user_api="blas"):
        pytest.skip("Requires a blas runtime.")

    def check_blas_num_threads(expected_num_threads):
        blas_controller = ThreadpoolController().select(user_api="blas")
        assert all(
            lib_controller.num_threads == expected_num_threads
            for lib_controller in blas_controller.lib_controllers
        )

    @controller.wrap(limits=1, user_api="blas")
    def outer_func():
        check_blas_num_threads(expected_num_threads=1)
        inner_func()
        check_blas_num_threads(expected_num_threads=1)

    @controller.wrap(limits=2, user_api="blas")
    def inner_func():
        check_blas_num_threads(expected_num_threads=2)

    outer_func()

    assert ThreadpoolController().info() == original_info


def test_custom_controller():
    # Check that a custom controller can be used to change the number of threads
    # used by a library.
    try:
        import tests._pyMylib  # noqa
    except:  # noqa: E722
        pytest.skip("requires my_thread_lib to be compiled")

    controller = ThreadpoolController()
    original_info = controller.info()

    mylib_controller = controller.select(user_api="my_threaded_lib")

    # my_threaded_lib has been found and there's 1 matching shared library
    assert len(mylib_controller.lib_controllers) == 1
    mylib_controller = mylib_controller.lib_controllers[0]

    # we linked against my_threaded_lib v2.0 and by default it uses 42 thread
    assert mylib_controller.version == "2.0"
    assert mylib_controller.num_threads == 42

    # my_threaded_lib exposes an additional info "some_attr":
    assert mylib_controller.info()["some_attr"] == "some_value"

    with controller.limit(limits=1, user_api="my_threaded_lib"):
        assert mylib_controller.num_threads == 1

    assert ThreadpoolController().info() == original_info


def test_threadpool_controller_repeated_init():
    """Stress-test repeated library discovery.

    Non-regression test for a Windows-specific problem where DLLs loaded or
    unloaded concurrently during discovery could raise an OSError. The failure
    was originally reproduced after importing OpenCV on Windows conda-forge;
    see https://github.com/joblib/threadpoolctl/issues/217
    """
    pytest.importorskip("cv2")

    for _ in range(100):
        ThreadpoolController()


@pytest.mark.skipif(
    sys.platform not in ("win32", "darwin") or sys.version_info[:2] < (3, 14),
    reason="ctypes.util.dllist is only available on Python 3.14+",
)
def test_dllist_used_on_windows_and_macos():
    """Python 3.14+ lists libraries with ctypes.util.dllist on Windows and macOS."""
    calls = []
    controller = ThreadpoolController._from_controllers([])
    controller._find_libraries_with_python = calls.append
    controller._load_libraries()
    assert calls == [threadpoolctl.dllist]
    assert threadpoolctl.dllist is not None


def test_dllist_oserror_emits_warning():
    """dllist listing failures warn instead of raising, so they can be reported."""

    def boom():
        raise OSError("EnumProcessModules failed: simulated race")

    controller = ThreadpoolController._from_controllers([])
    with pytest.warns(RuntimeWarning, match="ctypes.util.dllist failed"):
        controller._find_libraries_with_python(boom)
    assert controller.lib_controllers == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only test")
def test_windows_library_path_longer_than_max_path(tmp_path):
    """OpenBLAS loaded from a path longer than MAX_PATH is discovered.

    Covers both Windows enumerators: ``ctypes.util.dllist`` on Python 3.14+
    (``GetModuleFileNameW`` with a large buffer) and the Toolhelp /
    ``GetModuleFileNameExW`` path on older Pythons.

    Regression test inspired by the local repro in
    https://github.com/joblib/threadpoolctl/pull/189#issuecomment-2714235916
    """
    src_dll = get_openblas_dll_path()
    if src_dll is None:
        pytest.skip("Requires OpenBLAS on Windows")

    long_path = make_long_windows_path(
        tmp_path, "libopenblas_long_path_test.dll", min_length=261
    )
    extended_path = os.path.abspath(str(long_path))
    # Win32 APIs reject paths longer than MAX_PATH unless they use the
    # extended-length prefix ``\\?\``. Skip rewriting if abspath already
    # returned that form.
    if not extended_path.startswith("\\\\?\\"):
        # UNC paths (``\\server\share\...``) need ``\\?\UNC\server\share\...``
        # rather than ``\\?\\server\...``.
        if extended_path.startswith("\\\\"):
            extended_path = "\\\\?\\UNC\\" + extended_path[2:]
        else:
            extended_path = "\\\\?\\" + extended_path
    shutil.copy2(src_dll, extended_path)
    ctypes.CDLL(extended_path)

    expected_path = os.path.abspath(str(long_path))
    # Compare using the canonical path without the ``\\?\`` prefix.
    # ``\\?\C:\...`` becomes ``C:\...``; ``\\?\UNC\server\share`` becomes
    # ``\\server\share``.
    if expected_path.startswith("\\\\?\\"):
        expected_path = expected_path[4:]
        if expected_path.startswith("UNC\\"):
            expected_path = "\\\\" + expected_path[4:]
    expected_path = os.path.normcase(os.path.normpath(expected_path))
    openblas_info = ThreadpoolController().select(internal_api="openblas").info()

    long_path_entries = [info for info in openblas_info if len(info["filepath"]) > 260]
    assert len(long_path_entries) >= 1
    normalized_filepaths = []
    for info in long_path_entries:
        filepath = info["filepath"]
        # Same prefix stripping as expected_path so discovery results match
        # whether the enumerator kept ``\\?\``: dllist (Python 3.14+) or
        # GetModuleFileNameExW on the Toolhelp / EnumProcessModulesEx path.
        if filepath.startswith("\\\\?\\"):
            filepath = filepath[4:]
            if filepath.startswith("UNC\\"):
                filepath = "\\\\" + filepath[4:]
        normalized_filepaths.append(os.path.normcase(os.path.normpath(filepath)))
    assert expected_path in normalized_filepaths


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only test")
@pytest.mark.skipif(
    threadpoolctl.dllist is not None,
    reason="Python 3.14+ dllist does not apply the internal path length limit",
)
def test_windows_library_path_exceeds_internal_limit(tmp_path, monkeypatch):
    """Libraries with a path longer than the internal limit are ignored.

    Regression test inspired by the local repro in
    https://github.com/joblib/threadpoolctl/pull/189#issuecomment-2714235916
    """
    src_dll = get_openblas_dll_path()
    if src_dll is None:
        pytest.skip("Requires OpenBLAS on Windows")

    monkeypatch.setattr(threadpoolctl, "_WINDOWS_MAX_LIBRARY_PATH_LENGTH", 300)

    long_path = make_long_windows_path(
        tmp_path, "libopenblas_path_too_long.dll", min_length=400
    )
    extended_path = os.path.abspath(str(long_path))
    # Copy/load still need the Win32 extended-length prefix ``\\?\`` because
    # 400 characters is past MAX_PATH, even though this test's internal limit
    # is 300. Do not rewrite if abspath already returned that prefix.
    if not extended_path.startswith("\\\\?\\"):
        # Drive paths become ``\\?\C:\...``. UNC paths (``\\server\share\...``)
        # must use ``\\?\UNC\server\share\...``, not ``\\?\\server\...``.
        if extended_path.startswith("\\\\"):
            extended_path = "\\\\?\\UNC\\" + extended_path[2:]
        else:
            extended_path = "\\\\?\\" + extended_path
    shutil.copy2(src_dll, extended_path)
    ctypes.CDLL(extended_path)

    expected_path = os.path.abspath(str(long_path))
    # Assert absence using the unprefixed form. Discovery may report
    # ``\\?\C:\...`` or ``\\?\UNC\...``; stripping those prefixes (and turning
    # ``UNC\`` back into ``\\``) keeps the comparison independent of that.
    if expected_path.startswith("\\\\?\\"):
        expected_path = expected_path[4:]
        if expected_path.startswith("UNC\\"):
            expected_path = "\\\\" + expected_path[4:]
    expected_path = os.path.normcase(os.path.normpath(expected_path))
    with pytest.warns(RuntimeWarning, match="path too long"):
        info = ThreadpoolController().info()

    filepaths = set()
    for entry in info:
        if "filepath" not in entry:
            continue
        filepath = entry["filepath"]
        # Same prefix stripping as expected_path. Without it, a ``\\?\``
        # filepath would not match expected_path and the "ignored" assertion
        # could pass even if the library was actually discovered.
        if filepath.startswith("\\\\?\\"):
            filepath = filepath[4:]
            if filepath.startswith("UNC\\"):
                filepath = "\\\\" + filepath[4:]
        filepaths.add(os.path.normcase(os.path.normpath(filepath)))
    assert expected_path not in filepaths


def parse_version(version: str) -> list[int]:
    return list(map(int, version.split(".")))


@pytest.fixture(
    params=[
        (
            {"internal_api": "openblas"},
            lambda lib: (
                lib.threading_layer == "openmp"
                # For Windows support, see
                # https://github.com/joblib/threadpoolctl/issues/230
                and sys.platform in ("linux", "darwin")
                and parse_version(lib.version) >= parse_version("0.3.34")
            ),
        ),
        (
            {"internal_api": "mkl"},
            lambda _lib: True,
        ),
    ],
    # ids correspond to the params above:
    ids=["openblas-openmp", "mkl"],
)
def thread_local_blas_lib(request) -> LibController:
    """Create all LibControllers that use a thread-local setting."""
    select_filter, extra_check = request.param
    controller = ThreadpoolController().select(**select_filter)
    if not controller.lib_controllers:
        pytest.skip(f"{select_filter} controller not found")

    libs = [
        lib
        for lib in controller.lib_controllers
        if extra_check(lib) and lib.internal_api == select_filter["internal_api"]
    ]
    if not libs:
        pytest.skip("No libraries matched the requirements")

    assert len(libs) == 1
    return libs[0]


def test_setting_limit_on_thread_local_blas_api_is_reported_as_thread_local(
    thread_local_blas_lib: LibController,
) -> None:
    """
    Setting the number of threads for libraries that support thread-local
    setting API is reported as doing so.

    This doesn't check actual behavior, only reported behavior.
    """
    lib = thread_local_blas_lib
    scope = _determine_thread_limit_scope(lib.get_num_threads, lib.set_num_threads)
    assert scope == "current_thread"


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("strace") is None,
    reason="requires strace on Linux",
)
def test_setting_limit_on_thread_local_blas_api_is_actually_thread_local(
    thread_local_blas_lib: LibController,
) -> None:
    """
    Setting the number of threads for libraries that support thread-local
    setting API actually does so.
    """

    # The test script uses NumPy, there might be multiple BLAS in this test
    # process, and we want to only run if _NumPy_ uses that library.
    # So check that before proceeding.
    output = json.loads(
        subprocess.check_output(
            [
                "python",
                "-c",
                "import numpy, json, threadpoolctl; print(json.dumps(threadpoolctl.threadpool_info()))",
            ]
        )
    )
    found_correct_blas = False
    for library in output:
        if library["internal_api"] == thread_local_blas_lib.internal_api:
            found_correct_blas = True
            break
    if not found_correct_blas:
        pytest.skip("NumPy doesn't use the BLAS we want to test")

    def num_threads_created(limit: int) -> int:
        result = 0
        for line in subprocess.check_output(
            [
                "strace",
                "-f",
                "-e",
                "clone3",
                "python",
                "-m",
                "tests._limit_blas",
                str(limit),
            ],
            stderr=subprocess.STDOUT,
        ).splitlines():
            if b"clone3(" in line and b"CLONE_THREAD" in line:
                result += 1
        return result

    # _limit_blas runs BLAS operations in 2 Python threads, so by changing the
    # BLAS limit from 1 to 4 we expect an extra 2 * (4 - 1) == 6 threads.
    nmc_1 = num_threads_created(1)
    nmc_4 = num_threads_created(4)
    assert nmc_4 - nmc_1 == 6


@pytest.mark.skipif(os.getenv("CONDA_PREFIX") is None, reason="conda-specific test")
@pytest.mark.parametrize("module", ["numpy", "scipy.linalg"])
def test_conda_blas_detection_after_import(module):
    pytest.importorskip(module)

    info = threadpool_info_from_subprocess(module)

    conda = shutil.which("conda") or shutil.which("micromamba") or shutil.which("mamba")
    if conda is None:
        pytest.skip("conda, micromamba, or mamba not found")

    conda_list_output = subprocess.check_output([conda, "list", "--json"], text=True)
    conda_list_items = json.loads(conda_list_output)
    blas_names_from_conda = [
        each["name"]
        for each in conda_list_items
        if any(blas_lib in each["name"] for blas_lib in ["openblas", "mkl"])
    ]
    blas_names_from_conda = [each.replace("lib", "") for each in blas_names_from_conda]

    if "accelerate" in conda_list_output:
        pytest.skip("threadpoolctl does not know how to inspect Accelerate")

    if not blas_names_from_conda:
        pytest.skip(
            f"{module} has been installed with pip, this is a conda-specific test"
        )

    blas_info = select(info, user_api="blas")
    assert len(blas_info) > 0

    # Flexiblas is built from source on our CI. At the time of writing, it is not
    # available in the conda-forge channel.
    blas_names_from_threadpoolctl = [
        each["internal_api"]
        for each in blas_info
        if each["internal_api"] != "flexiblas"
    ]
    assert set(blas_names_from_threadpoolctl).issubset(blas_names_from_conda)


def test_controller_parallelism_no_deadlocks():
    """
    Creating a controller in parallel to itself and other operations loading
    shared libraries does not cause deadlocks.

    Non-regression test for https://github.com/joblib/threadpoolctl/issues/239
    """
    if sys.platform != "linux":
        pytest.skip("Testing glibc on Linux")

    # Deadlock isn't always reliable, so run multiple times:
    for _ in range(10):
        process = subprocess.run(  # noqa: PLW1510
            [sys.executable, "-m", "tests._dl_iterate_phdr_deadlock"], timeout=10
        )

        if process.returncode == 7:
            # Special code indicating it couldn't load any shared libraries.
            pytest.skip("Couldn't find any of the exected shared libraries")

        # Special code indicating success:
        assert process.returncode == 17


def test_get_cached_controller():
    """
    ``get_cached_controller()`` returns a cached ``ThreadpoolController``, and
    invalidates the cache if new modules are imported.
    """
    pytest.importorskip("numpy")
    controller = ThreadpoolController().select(user_api="blas")
    if not controller.lib_controllers:
        pytest.skip("No BLAS in NumPy")

    process = subprocess.run(
        [sys.executable, "-m", "tests._get_cached_controller"], timeout=10, check=False
    )

    # Special code indicating success:
    assert process.returncode == 17


def test_get_cached_controller_concurrent_reset_never_returns_none():
    """Concurrent reset must not make ``get_cached_controller()`` return None.

    One thread reads the cache while another invalidates it. A stale
    ``ThreadpoolController`` is acceptable; ``None`` is not, because callers
    do ``get_cached_controller().limit(...)``.
    """
    deadline = time.monotonic() + 0.2
    failures = []
    observed = 0

    def reader():
        nonlocal observed
        while True:
            controller = get_cached_controller()
            observed += 1
            if controller is None or not isinstance(controller, ThreadpoolController):
                failures.append(controller)
                return
            if time.monotonic() >= deadline:
                return

    def resetter():
        while time.monotonic() < deadline:
            reset_cached_controller()

    reader_thread = Thread(target=reader)
    reset_thread = Thread(target=resetter)
    try:
        reader_thread.start()
        reset_thread.start()
        reader_thread.join(timeout=2)
        reset_thread.join(timeout=2)
        assert not reader_thread.is_alive()
        assert not reset_thread.is_alive()
    finally:
        reset_cached_controller()

    assert observed > 0
    assert failures == []


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="ctypes.util is only avoided on Linux (#225) in Python 3.14",
)
@pytest.mark.skipif(
    sys.version_info[:2] >= (3, 15),
    reason="Python 3.15 shouldn't have the issue in #225",
)
def test_linux_does_not_import_ctypes_util():
    # ctypes.util on CPython 3.14 Linux allocates a process-lifetime CFUNCTYPE
    # callback; importing it in the parent is enough to abort after fork with
    # some libffi builds. See https://github.com/joblib/threadpoolctl/issues/225.
    path = os.path.dirname(os.path.dirname(__file__))
    env = os.environ.copy()
    env["PYTHONPATH"] = path + os.pathsep + env.get("PYTHONPATH", "")
    script = """
import sys
import threadpoolctl
assert "ctypes.util" not in sys.modules, sorted(sys.modules)
threadpoolctl.threadpool_info()
assert "ctypes.util" not in sys.modules
"""
    subprocess.check_call([sys.executable, "-c", script], env=env)


@pytest.mark.skipif(
    not cython_extensions_compiled, reason="Requires cython extensions to be compiled"
)
@pytest.mark.parametrize(["api1", "api2"], [("blas", "openmp"), ("openmp", "blas")])
def test_restore_only_restores_modified_limits(api1, api2, request):
    flexiblas_controller = ThreadpoolController().select(internal_api="flexiblas")
    if flexiblas_controller:
        pytest.skip(
            "FlexiBLAS has issues with get_num_threads() because of "
            "different behavior from wrapped OpenBLAS"
        )

    try:
        lib1 = ThreadpoolController().select(user_api=api1).lib_controllers[0]
        orig_limit1 = lib1.get_num_threads()
        lib2 = ThreadpoolController().select(user_api=api2).lib_controllers[0]
        orig_limit2 = lib2.get_num_threads()
    except IndexError:
        pytest.skip("need both BLAS and OpenMP")
    if orig_limit1 < 3 or orig_limit2 < 3:
        pytest.skip("need at least 3 cores")

    # Best effort to restore the a neutral state in case of test
    # failure.
    restore_limiter = threadpool_limits(limits=None)
    request.addfinalizer(restore_limiter.restore_original_limits)

    limiter1 = threadpool_limits(1, user_api=api1)
    assert lib1.get_num_threads() == 1
    assert limiter1.get_original_num_threads() == {api1: orig_limit1}
    limiter2 = threadpool_limits(2, user_api=api2)
    assert lib2.get_num_threads() == 2
    assert limiter2.get_original_num_threads() == {api2: orig_limit2}

    # This should only overwrite limits for api1, not api2:
    limiter1.restore_original_limits()
    assert lib1.get_num_threads() == orig_limit1
    assert lib2.get_num_threads() == 2

    # This should only overwrite limits for api2, not api1:
    limiter2.restore_original_limits()
    assert lib1.get_num_threads() == orig_limit1
    assert lib2.get_num_threads() == orig_limit2

    # limit=None should restore everthing:
    limiter_all = threadpool_limits(limits=None)
    assert {
        k: v
        for k, v in limiter_all.get_original_num_threads().items()
        if k in (api1, api2)
    } == {
        api1: orig_limit1,
        api2: orig_limit2,
    }
    assert lib1.get_num_threads() == orig_limit1
    assert lib2.get_num_threads() == orig_limit2
    threadpool_limits(1, user_api=api1)
    threadpool_limits(2, user_api=api2)
    assert lib1.get_num_threads() == 1
    assert lib2.get_num_threads() == 2
    limiter_all.restore_original_limits()
    assert lib1.get_num_threads() == orig_limit1
    assert lib2.get_num_threads() == orig_limit2


@pytest.mark.parametrize(
    "platform, runtime",
    [
        ("emscripten", "pyodide_029"),
        ("emscripten", "pyodide_old"),
        ("emscripten", "pyjs"),
        ("emscripten", "other"),
        ("other_platform", "pyodide_029"),
    ],
)
def test_find_libraries_emscripten(monkeypatch, tmp_path, platform, runtime):
    import types
    import warnings

    import threadpoolctl

    existing_lib = str(tmp_path / "libopenblas.so")
    with open(existing_lib, "wb"):
        pass
    missing_lib = "libopenblas.so"
    fake_libs = [missing_lib, existing_lib]

    monkeypatch.setattr(threadpoolctl, "_HAS_PROCFS", False)
    monkeypatch.setattr(threadpoolctl, "dllist", None)
    monkeypatch.setattr(sys, "platform", platform)

    # Ensure clean module state for pyodide / pyodide_js / pyjs
    for mod in ("pyodide", "pyodide_js", "pyodide_js._module", "pyjs"):
        monkeypatch.delitem(sys.modules, mod, raising=False)

    if runtime in ("pyodide_029", "pyodide_old"):
        if runtime == "pyodide_029":
            loaded = types.SimpleNamespace(as_py_json=lambda: list(fake_libs))
        else:
            loaded = types.SimpleNamespace(as_object_map=lambda: list(fake_libs))
        monkeypatch.setitem(sys.modules, "pyodide", types.ModuleType("pyodide"))
        pyodide_js = types.ModuleType("pyodide_js")
        pyodide_js_module = types.ModuleType("pyodide_js._module")
        pyodide_js_module.LDSO = types.SimpleNamespace(loadedLibsByName=loaded)
        pyodide_js._module = pyodide_js_module
        monkeypatch.setitem(sys.modules, "pyodide_js", pyodide_js)
        monkeypatch.setitem(sys.modules, "pyodide_js._module", pyodide_js_module)
    elif runtime == "pyjs":
        # pyjs also installs a pyodide polyfill without pyodide_js
        monkeypatch.setitem(sys.modules, "pyodide", types.ModuleType("pyodide"))
        pyjs = types.ModuleType("pyjs")
        pyjs._module = types.SimpleNamespace(
            LDSO=types.SimpleNamespace(loadedLibsByName=fake_libs)
        )
        pyjs.js = types.SimpleNamespace(
            Object=types.SimpleNamespace(keys=lambda obj: list(obj))
        )
        pyjs.to_py = lambda obj: list(obj)
        monkeypatch.setitem(sys.modules, "pyjs", pyjs)

    seen_paths = []
    monkeypatch.setattr(
        ThreadpoolController,
        "_make_controller_from_path",
        lambda self, filepath: seen_paths.append(filepath),
    )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        ThreadpoolController()

    assert record == []
    if runtime == "other":
        assert seen_paths == []
    else:
        assert seen_paths == [existing_lib]
