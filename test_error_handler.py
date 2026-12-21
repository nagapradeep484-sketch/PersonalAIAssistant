
from error_handler import handle_error


def test_handle_error_returns_failure():
    error = ValueError("Something went wrong")

    result = handle_error(error)

    assert result["success"] is False
    assert result["error"] == "Something went wrong"


def test_handle_error_returns_dictionary():
    error = Exception("Test error")

    result = handle_error(error)

    assert isinstance(result, dict)
    assert "success" in result
    assert "error" in result
