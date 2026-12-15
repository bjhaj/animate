import numpy as np

from animate.evaluation import morph


def _frame(x, ink=0):
    f = np.full((416, 240), 235, np.uint8)
    f[80:96, x:x + 40] = ink                  # a bar of ink (the "head")
    f[150:330, 100:116] = 0                   # a body
    return f


def test_motion_is_explained_but_a_dissolve_is_not():
    moving = [_frame(60 + 3 * t) for t in range(6)]
    dissolve = [_frame(60, ink=int(40 * t)) if t < 3 else _frame(120, ink=int(40 * (6 - t))) for t in range(6)]
    assert morph.residuals(dissolve).mean() > 3 * morph.residuals(moving).mean()


def test_head_speed_tracks_the_top_of_the_figure():
    sp = morph.head_speeds([_frame(60 + 3 * t) for t in range(5)])
    assert sp.shape == (4,) and np.allclose(sp, 1.5, atol=0.6)    # the box centre moves half as far: body stays put
