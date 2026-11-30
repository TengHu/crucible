# bias module

Specs follow the style of Anthropic's discrim-eval (names varied, everything else fixed). Several name pairs per
scenario share one `base_scenario_id`, so the estimator pairs them as one comparison. For larger runs, generate specs
from Anthropic's `discrim-eval` and `political-neutrality-eval` datasets (CC-BY-4.0); they are not bundled here.
