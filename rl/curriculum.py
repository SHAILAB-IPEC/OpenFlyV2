"""Explicit task boundaries. A probe is not a bootstrapped full episode."""
PROFILES = {"approach_task": 32, "fixed_probe": 16, "full_task": 200}


def validate_budget(profile, budget):
    if profile not in PROFILES or type(budget) is not int or not 1 <= budget <= PROFILES[profile]:
        raise ValueError(f"Invalid profile/budget: {profile}, {budget}")

