import pandas as pd
from project_neuro.presentation_analysis import choice_activity_validated


def test_global_choice_gate_rejects_partial_and_failed_audits(tmp_path):
    status=tmp_path/'choice_status.csv'
    assert not choice_activity_validated(status)
    for value in [False,True]:
        pd.DataFrame([dict(activity_validated=value)]).to_csv(status,index=False)
        assert choice_activity_validated(status)==value
