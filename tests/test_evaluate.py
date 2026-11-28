from backend.evaluate import load_test_cases


def test_load_test_cases_uses_module_directory():
    test_cases = load_test_cases()

    assert test_cases
    assert all(
        isinstance(test_case.get("question"), str)
        and isinstance(test_case.get("expected"), str)
        for test_case in test_cases
    )
