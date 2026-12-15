import base64
import gzip

import numpy as np

from dsv import website as W


def unpack(pk):
    buf = gzip.decompress(base64.b64decode(pk.encoded()))
    out = {}
    for s in pk.sections:
        a = np.frombuffer(buf, s["dtype"], s["length"], s["offset"]).reshape(s["shape"])
        assert s["offset"] % 8 == 0
        if s["delta"]:
            a = np.cumsum(a, axis=-1, dtype=a.dtype)          # wraps like the browser's typed arrays
        out[s["name"]] = a / s["scale"] if s["scale"] else a
    return out


def test_pack_round_trip_with_deltas_scales_and_wraparound():
    rng = np.random.default_rng(0)
    x = rng.uniform(-60, 60, (3, 50))                          # metres -> cm, int16, deltas
    x[1, 10] = 59.99
    x[1, 11] = -59.99                                          # a jump larger than int16 can hold as a delta
    frames = np.cumsum(rng.integers(1, 5, 50)) + 30000
    p = rng.uniform(0, 1, 50)
    pk = W._Pack()
    pk.add("x", x, "<i2", delta=True, scale=100)
    pk.add("frame", frames, "<i4", delta=True)
    pk.add("st", rng.integers(0, 3, (3, 50)), "<u1")
    pk.add("p", p, "<u2", scale=65535)
    pk.add("rd", p * 0.1, "<f4")
    got = unpack(pk)
    assert np.abs(got["x"] - x).max() <= 0.005 + 1e-9
    assert (got["frame"] == frames).all()
    assert np.abs(got["p"] - p).max() <= 1 / 65535
    assert np.allclose(got["rd"], p * 0.1, atol=1e-7)


def test_ffill_rows_carries_last_present_value():
    a = np.array([[np.nan, 1.0, np.nan, 3.0, np.nan], [5.0, np.nan, np.nan, np.nan, 2.0]])
    present = ~np.isnan(a)
    out = W._ffill_rows(a, present)
    assert out.tolist() == [[1.0, 1.0, 1.0, 3.0, 3.0], [5.0, 5.0, 5.0, 5.0, 2.0]]


def test_model_constants_match_the_package():
    from dsv import defense as DF, value as V
    c = W.model_constants()
    n = lambda gs: sum(len(DF.SITUATION_GROUPS[g]) for g in gs)  # noqa: E731
    assert len(c["two_part"]) == 1 + 2 + 7 + n(c["situation"]["groups"]) + 1
    assert len(c["typical"]) == 1 + 7 + 1 + n(c["situation"]["typical_groups"])
    assert c["situation"]["names"] == list(DF.SITUATION)
    assert c["run"]["mix"] == V.OPEN_DATA_CARRIER_RUN.mix and c["run"]["run"] == V.OPEN_DATA_CARRIER_RUN.run
    assert c["cover_coef"] == DF.OPEN_DATA_TWO_PART.cover_effect
    assert set(c["pc"]) >= {"t_react", "sigma", "sigma_extrap", "lam", "ball_speed", "dt", "t_max", "tol"}
