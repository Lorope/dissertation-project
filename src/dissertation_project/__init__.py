import logging
import warnings

logging.getLogger("__cvxpy__").addFilter(
    lambda record: "importing solver" not in record.getMessage()
)
warnings.filterwarnings(
    "ignore",
    message=r"builtin type (SwigPyPacked|SwigPyObject|swigvarlink) has no __module__ attribute",
    category=DeprecationWarning,
)

warnings.filterwarnings(
    "ignore",
    message=".*force_all_finite.*",
    category=FutureWarning,
)
