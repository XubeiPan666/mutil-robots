import pytest

from r1_gpt6.robofactory.generate import schema, validate


@pytest.mark.parametrize("n", range(1, 5))
def test_multiarm(n):
    row = [0, 0, .1, .99, 0, 0, 0, -1] * n
    assert schema(n, 50)["properties"]["points"]["items"]["maxItems"] == len(row)
    assert validate([row] * 50, n, 50)[0, -1, 3] == 1
    for bad in ([row] * 51, [row[:-1]], [row[:-1] + [2]], [row[:-1] + [float("nan")]]):
        with pytest.raises(ValueError):
            validate(bad, n, 50)
