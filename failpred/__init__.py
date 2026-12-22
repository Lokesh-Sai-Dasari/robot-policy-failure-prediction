"""failpred: can a learned robot policy tell when it is about to fail?

An ensemble of behaviour-cloning policies is trained on human PushT
demonstrations, rolled out in the gym-pusht simulator, and its early
disagreement is scored as a predictor of eventual task failure.
"""

__version__ = "0.1.0"
