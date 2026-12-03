"""features.py -- feature flags for a release.

APPROXIMATION_ENABLED  the Approximation workspace (modules/approximation):
                       the simultaneous-approximation construction. Off for
                       1.0 -- the composition root (phoenix.py) does not
                       attach its panel, so there is no Explore |
                       Approximation switch and no other way in. The module,
                       its kernel and its tests are kept (and still built and
                       run in CI); turning this on brings the workspace back
                       unchanged.
"""

APPROXIMATION_ENABLED = False
