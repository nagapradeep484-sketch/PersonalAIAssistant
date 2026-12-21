
from datetime import datetime

from tools import calculator, get_datetime


def test_calculator_multiplication():
    result = calculator.invoke({
        "a": 5,
        "b": 4
    })

    assert result == 20


def test_calculator_with_decimal():
    result = calculator.invoke({
        "a": 2.5,
        "b": 4
    })

    assert result == 10.0


def test_calculator_with_zero():
    result = calculator.invoke({
        "a": 100,
        "b": 0
    })

    assert result == 0


def test_get_datetime():
    result = get_datetime.invoke({})

    assert isinstance(result, str)

    parsed_datetime = datetime.strptime(
        result,
        "%Y-%m-%d %H:%M:%S"
    )

    assert isinstance(parsed_datetime, datetime)
