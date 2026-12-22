import pytest

collect_ignore = [
    "tests/empirical_scope_observation.py",
    "tests/_openmp_test_helper.py",
    "tests/_limit_blas.py",
    "tests/_dl_iterate_phdr_deadlock.py",
    "tests/_get_cached_controller.py",
]


@pytest.fixture(autouse=True)
def reset_openblas_controlling_thread():
    from threadpoolctl import OpenBLASController

    try:
        yield
    finally:
        OpenBLASController.clear_controlling_thread(force=True)


@pytest.fixture(autouse=True)
def ensure_threadpoolctl_limits_do_not_leak(request):
    if (
        request.function is not None
        and getattr(request.function, "__name__", None) == "test_libomp_libiomp_warning"
    ):
        # This test is checking that the broken combination of libomp and
        # libiomp imported together results in a warning. Since the combination
        # is in fact broken, we specifically don't want to run threadpoolctl
        # logic in that environment; it might break, and at best it will
        # trigger a warning we'd have to handle.
        yield
        return

    from threadpoolctl import get_cached_controller

    controller = get_cached_controller()

    def summarized_info():
        return {d["filepath"]: d["num_threads"] for d in controller.info()}

    original = summarized_info()
    try:
        yield
    finally:
        assert summarized_info() == original
