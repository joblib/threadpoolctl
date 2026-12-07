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
        and getattr(request.function, "__name__") == "test_libomp_libiomp_warning"
    ):
        # Don't check in this case:
        yield
        return

    from threadpoolctl import get_cached_controller

    controller = get_cached_controller()
    original = controller.info()
    try:
        yield
    finally:
        assert controller.info() == original
