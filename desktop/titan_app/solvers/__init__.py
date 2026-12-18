"""L1, L2 and L3 acquisition, fitting, matching and evaluation."""

MATCH_METHODS = ("baseline", "paired", "multiscale")


def validate_match_method(method, level):
    if method not in MATCH_METHODS:
        raise ValueError("Unknown local refinement method.")
    if method != "baseline" and level != "L3":
        raise ValueError(f"{method.capitalize()} refinement requires an L3 reference view.")
