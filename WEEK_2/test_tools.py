"""
Unit tests for the chatbot's tool functions (calculator, get_datetime).
These run entirely offline - no API key or network access needed.

Run with:
    python test_tools.py
"""

import re
from chatbot import calculator, get_datetime, run_tool


def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    return condition


def test_calculator():
    print("\n-- calculator() --")
    all_passed = True
    all_passed &= check("basic addition", calculator("2 + 2") == "4")
    all_passed &= check("order of operations", calculator("2 + 3 * 4") == "14")
    all_passed &= check("parentheses", calculator("(2 + 3) * 4") == "20")
    all_passed &= check("exponentiation", calculator("2 ** 10") == "1024")
    all_passed &= check("division", calculator("10 / 4") == "2.5")
    all_passed &= check("modulo", calculator("10 % 3") == "1")
    all_passed &= check("unary minus", calculator("-5 + 10") == "5")
    all_passed &= check(
        "division by zero handled gracefully",
        "division by zero" in calculator("1 / 0"),
    )
    all_passed &= check(
        "malicious input rejected (no eval/exec)",
        calculator("__import__('os').system('echo pwned')").startswith("Error"),
    )
    all_passed &= check(
        "non-arithmetic input rejected",
        calculator("hello world").startswith("Error"),
    )
    return all_passed


def test_get_datetime():
    print("\n-- get_datetime() --")
    all_passed = True
    date_str = get_datetime("date")
    time_str = get_datetime("time")
    both_str = get_datetime("both")

    all_passed &= check(
        "date format looks like 'Weekday, DD Month YYYY'",
        bool(re.match(r"^[A-Za-z]+, \d{2} [A-Za-z]+ \d{4}$", date_str)),
    )
    all_passed &= check(
        "time format looks like 'HH:MM:SS'",
        bool(re.match(r"^\d{2}:\d{2}:\d{2}$", time_str)),
    )
    all_passed &= check(
        "'both' contains both date and time components",
        "," in both_str and ":" in both_str,
    )
    all_passed &= check(
        "default format (no arg) does not error",
        len(get_datetime()) > 0,
    )
    return all_passed


def test_run_tool_dispatch():
    print("\n-- run_tool() dispatch --")
    all_passed = True
    all_passed &= check(
        "dispatches to calculator correctly",
        run_tool("calculator", {"expression": "5 * 5"}) == "25",
    )
    all_passed &= check(
        "dispatches to get_datetime correctly",
        len(run_tool("get_datetime", {"format": "date"})) > 0,
    )
    all_passed &= check(
        "unknown tool name handled gracefully",
        "unknown tool" in run_tool("nonexistent_tool", {}),
    )
    return all_passed


if __name__ == "__main__":
    results = [test_calculator(), test_get_datetime(), test_run_tool_dispatch()]
    print("\n" + "=" * 40)
    if all(results):
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED - see [FAIL] lines above")
        raise SystemExit(1)
