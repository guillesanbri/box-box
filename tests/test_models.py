from boxbox.models import request_seed


def test_request_seed_is_stable():
    # fixed value: the same in every process (sha256, not Python's salted hash())
    assert request_seed(1, "0000011_08299_d_0000012_0") == request_seed(1, "0000011_08299_d_0000012_0")
    assert request_seed(1, "0000011_08299_d_0000012_0") == 0x2F2FCE88 >> 1


def test_request_seed_differs_per_item_turn_and_run():
    seeds = {request_seed(s, item, turn) for s in (0, 1) for item in ("a", "b") for turn in (0, 1, 2)}
    assert len(seeds) == 12
    assert all(0 <= s < 2 ** 31 for s in seeds)
