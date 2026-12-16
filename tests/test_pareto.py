import pandas as pd

from pareto import aggregate_repeated_evaluations, extract_pareto_front


def test_repeated_configuration_uses_median_not_best():
    frame = pd.DataFrame([
        {"genotype_id": "a", "val_error": 0.1, "params_m": 2.0},
        {"genotype_id": "a", "val_error": 0.9, "params_m": 2.0},
        {"genotype_id": "b", "val_error": 0.4, "params_m": 1.0},
    ])
    aggregated = aggregate_repeated_evaluations(frame, ["val_error", "params_m"])
    a = aggregated[aggregated.genotype_id == "a"].iloc[0]
    assert a.val_error == 0.5


def test_front_is_computed_over_full_history():
    frame = pd.DataFrame([
        {"genotype_id": "a", "val_error": 0.2, "params_m": 2.0},
        {"genotype_id": "b", "val_error": 0.3, "params_m": 1.0},
        {"genotype_id": "c", "val_error": 0.4, "params_m": 3.0},
    ])
    front = extract_pareto_front(frame, ["val_error", "params_m"])
    assert set(front.genotype_id) == {"a", "b"}
