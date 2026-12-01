import importlib.util
from pathlib import Path
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('reconcile', Path(__file__).resolve().parents[1] / 'scripts/19_behavior_clock_reconciliation.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_daylight_saving_diagnostic():
    reference = '2023-03-15T14:00:45-05:00'
    assert module.epoch(reference) - module.epoch(reference, True) == 3600
    assert module.epoch('2023-02-28T14:00:01-05:00') == module.epoch('2023-02-28T14:00:01-05:00', True)
    with pytest.raises(ValueError):
        module.epoch('2023-03-15T14:00:45')


def test_trial_key_matching_reorders_and_checks_labels():
    labels = pd.DataFrame({'trial_num':[1,2], 'player':[0,1], 'reward':[1,0], 'choice_a0':[1,-1],
                           'choice_a1':[-1,1], 'touched_polls':[3,4]})
    table = labels.copy()
    table['trial_idx'] = [0,1]
    result = module.match_csv(table.iloc[::-1], labels)
    assert result.trial_idx.tolist() == [0,1]
    table.loc[0,'reward'] = 0
    with pytest.raises(ValueError, match='reward'):
        module.match_csv(table, labels)
