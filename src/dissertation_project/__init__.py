import logging

logging.getLogger("__cvxpy__").addFilter(
    lambda record: "importing solver" not in record.getMessage()
)
