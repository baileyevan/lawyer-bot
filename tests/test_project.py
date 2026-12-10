import sys


def test_python_is_3_12():
    assert sys.version_info[:2] == (3, 12)


def test_package_imports():
    import lawyer_bot

    assert lawyer_bot.__version__
