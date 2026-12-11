"""Tests for public API docstrings and numpydoc compliance."""

from __future__ import annotations

import inspect
import re

import pytest

import threadpoolctl

_FORMAT_PLACEHOLDERS = (
    "{USER_APIS}",
    "{INTERNAL_APIS}",
    "{BLAS_LIBS}",
    "{OPENMP_LIBS}",
)

_EXTRA_PUBLIC_METHODS = [
    (
        "threadpoolctl.OpenBLASController.clear_controlling_thread",
        threadpoolctl.OpenBLASController.clear_controlling_thread,
    ),
    ("threadpoolctl.FlexiBLASController.info", threadpoolctl.FlexiBLASController.info),
    (
        "threadpoolctl.FlexiBLASController.switch_backend",
        threadpoolctl.FlexiBLASController.switch_backend,
    ),
]

# Public objects whose docstring must include a Returns section (either because
# they return a value or because downstream libraries such as scikit-learn reuse
# their docstring on a wrapper function).
_OBJECTS_REQUIRING_RETURNS = {
    "threadpoolctl.LibController.get_num_threads",
    "threadpoolctl.LibController.get_version",
    "threadpoolctl.LibController.info",
    "threadpoolctl.ThreadpoolController.info",
    "threadpoolctl.ThreadpoolController.limit",
    "threadpoolctl.ThreadpoolController.limit_in_worker_thread",
    "threadpoolctl.ThreadpoolController.select",
    "threadpoolctl.ThreadpoolController.wrap",
    "threadpoolctl.get_cached_controller",
    "threadpoolctl.threadpool_info",
    "threadpoolctl.threadpool_limits",
    "threadpoolctl.threadpool_limits.get_original_num_threads",
    "threadpoolctl.threadpool_limits.wrap",
    "threadpoolctl.FlexiBLASController.info",
}

# numpydoc validation codes not enforced by threadpoolctl (matching
# scikit-learn's docstring validation conventions for functions/methods).
_IGNORED_NUMPYDOC_CODES = {"EX01", "SA01", "ES01"}


def _iter_public_api_objects():
    """Yield (qualname, obj) pairs for threadpoolctl's public API."""
    for name in threadpoolctl.__all__:
        obj = getattr(threadpoolctl, name)
        yield f"threadpoolctl.{name}", obj
        if inspect.isclass(obj):
            for member_name, member_obj in inspect.getmembers(obj):
                if member_name.startswith("_"):
                    continue
                raw_member = getattr(obj, member_name)
                if (
                    inspect.isfunction(member_obj)
                    or inspect.ismethod(member_obj)
                    or isinstance(raw_member, property)
                ):
                    yield f"threadpoolctl.{name}.{member_name}", raw_member
    yield from _EXTRA_PUBLIC_METHODS


def _documented_parameters(doc: str) -> set[str]:
    """Extract parameter names from a numpydoc Parameters section."""
    lines = doc.splitlines()
    for idx, line in enumerate(lines[:-1]):
        if line.strip() == "Parameters" and set(lines[idx + 1].strip()) == {"-"}:
            section_lines = lines[idx + 2 :]
            break
    else:
        return set()

    params = set()
    for idx, line in enumerate(section_lines):
        stripped = line.strip()
        if (
            idx + 1 < len(section_lines)
            and stripped
            and not line.startswith(" ")
            and set(section_lines[idx + 1].strip()) == {"-"}
            and len(section_lines[idx + 1].strip()) >= 3
        ):
            break
        if line and not line.startswith(" "):
            # Numpydoc parameter lines have the form "name : type" or "a, b : type"
            lhs = line.split(":", 1)[0]
            for param in lhs.split(","):
                name = param.strip()
                if name:
                    params.add(name)
    return params


def _has_section(doc: str, title: str) -> bool:
    lines = doc.splitlines()
    return any(
        lines[idx].strip() == title
        and len(lines[idx + 1].strip()) == len(title)
        and set(lines[idx + 1].strip()) == {"-"}
        for idx in range(len(lines) - 1)
    )


def _threadpool_limits_wrapper(limits=None, user_api=None):
    return threadpoolctl.threadpool_limits(limits=limits, user_api=user_api)


_threadpool_limits_wrapper.__doc__ = threadpoolctl.threadpool_limits.__doc__

_PUBLIC_API_OBJECTS = list(_iter_public_api_objects())


@pytest.mark.parametrize(
    "qualname, obj", _PUBLIC_API_OBJECTS, ids=[q for q, _ in _PUBLIC_API_OBJECTS]
)
def test_public_docstrings_formatted(qualname, obj):
    doc = inspect.getdoc(obj)
    assert doc, f"{qualname} is missing a docstring"
    for placeholder in _FORMAT_PLACEHOLDERS:
        assert placeholder not in doc, (
            f"{qualname} docstring has unformatted placeholder {placeholder}"
        )


@pytest.mark.parametrize(
    "qualname, obj", _PUBLIC_API_OBJECTS, ids=[q for q, _ in _PUBLIC_API_OBJECTS]
)
def test_public_docstrings_numpydoc_structure(qualname, obj):
    doc = inspect.getdoc(obj)
    assert doc, f"{qualname} is missing a docstring"
    lines = doc.splitlines()

    # Single-line summary ending with a period (numpydoc SS03, SS06)
    summary = lines[0].strip()
    assert summary.endswith("."), (
        f"{qualname} summary must end with a period: {summary!r}"
    )
    if len(lines) > 1:
        assert lines[1].strip() == "", (
            f"{qualname} summary must fit on a single line followed by a blank line"
        )

    # All signature parameters must be documented (numpydoc PR01)
    if not isinstance(obj, property):
        sig = inspect.signature(obj)
        expected_params = set()
        for param in sig.parameters.values():
            if param.name in ("self", "cls"):
                continue
            if param.kind is inspect.Parameter.VAR_KEYWORD:
                expected_params.add(f"**{param.name}")
            elif param.kind is inspect.Parameter.VAR_POSITIONAL:
                expected_params.add(f"*{param.name}")
            else:
                expected_params.add(param.name)

        documented = _documented_parameters(doc)
        missing = expected_params - documented
        assert not missing, f"{qualname} missing parameter docs: {sorted(missing)}"

    # Functions/methods returning a value must document Returns (numpydoc RT01)
    if qualname in _OBJECTS_REQUIRING_RETURNS:
        assert _has_section(doc, "Returns"), f"{qualname} is missing a Returns section"

    # Run full numpydoc validation when numpydoc is installed (without skipping
    # in environments where optional doc tools are not installed).
    try:
        from numpydoc.validate import validate
    except ImportError:
        return

    res = validate(qualname)
    ignored = _IGNORED_NUMPYDOC_CODES if not inspect.isclass(obj) else {"EX01", "SA01"}
    errors = [f"{code}: {msg}" for code, msg in res["errors"] if code not in ignored]
    assert not errors, f"numpydoc errors in {qualname}:\n" + "\n".join(errors)


def test_threadpool_limits_wrapper_docstring_numpydoc():
    # Regression test for #108: downstream wrappers (e.g. scikit-learn) copy
    # threadpool_limits.__doc__ onto a function and validate it with numpydoc.
    doc = inspect.getdoc(_threadpool_limits_wrapper)
    assert doc is not None
    assert _has_section(doc, "Returns")
    assert re.search(r"Returns\n-------\n\S+", doc)

    try:
        from numpydoc.validate import validate
    except ImportError:
        return

    res = validate(f"{__name__}._threadpool_limits_wrapper")
    errors = [
        f"{code}: {msg}"
        for code, msg in res["errors"]
        if code not in _IGNORED_NUMPYDOC_CODES
    ]
    assert not errors, "numpydoc errors in threadpool_limits wrapper:\n" + "\n".join(
        errors
    )
