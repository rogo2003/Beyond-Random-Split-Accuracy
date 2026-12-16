from model_spec import ModelSpec


def test_role_specific_run_ids_do_not_collide():
    searched = ModelSpec("mobilenetv3_small_050", 160, 0.2, "searched")
    baseline = ModelSpec("mobilenetv3_small_050", 160, 0.2, "baseline")
    proxy = ModelSpec("mobilenetv3_small_050", 160, 0.2, "proxy_validation")
    assert searched.configuration_id() == baseline.configuration_id() == proxy.configuration_id()
    assert len({searched.model_id(), baseline.model_id(), proxy.model_id()}) == 3
