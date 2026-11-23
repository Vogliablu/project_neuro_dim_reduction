"""Behavioral invariants and analytic-gradient checks for IBU."""
from dataclasses import replace
import unittest

import numpy as np
from scipy.special import ndtr, ndtri

from demo_ibu import synthetic_trials
from ibu import IBUParameters, fit, incongruency, objective, predict, prepare_sequence


class IBUTests(unittest.TestCase):
    def setUp(self):
        self.trials = synthetic_trials(35)
        self.sequence = prepare_sequence(self.trials, 'example', 'Observer')
        self.parameters = IBUParameters(sigma=1.3, alpha=.55, g=.3, gamma=.2)

    def test_analytic_gradient_matches_finite_differences(self):
        theta = self.parameters.theta()
        _, analytic = objective(theta, self.sequence)
        numeric = np.zeros(4)
        for j in range(4):
            step = np.eye(4)[j] * 1e-5
            numeric[j] = (objective(theta + step, self.sequence)[0] -
                          objective(theta - step, self.sequence)[0]) / 2e-5
        np.testing.assert_allclose(analytic, numeric, rtol=2e-5, atol=2e-5)

    def test_incongruency_changes_only_current_nr_readout(self):
        before = predict(self.sequence, self.parameters)
        after = predict(self.sequence, replace(self.parameters, gamma=.8))
        np.testing.assert_array_equal(before.belief_post, after.belief_post)
        d = incongruency(self.sequence.actor, self.sequence.own, self.sequence.reward)
        np.testing.assert_array_equal(before.switch_probability[d == 0], after.switch_probability[d == 0])
        self.assertTrue((after.switch_probability[d == 1] >= before.switch_probability[d == 1]).all())
        self.assertTrue((after.switch_probability[d == 1] > before.switch_probability[d == 1]).any())

    def test_alpha_sigma_rule_and_belief_independence(self):
        before = predict(self.sequence, self.parameters)
        changed = replace(self.parameters, alpha=.7, sigma=2.1)
        after = predict(self.sequence, changed)
        np.testing.assert_array_equal(before.belief_post, after.belief_post)
        q = 1 / (1 + np.exp(self.sequence.own * after.belief_post.to_numpy()))
        q = np.clip(q, 1e-10, 1 - 1e-10)
        d = incongruency(self.sequence.actor, self.sequence.own, self.sequence.reward)
        z = .7 * ndtri(q) + (.7 - 1) / (2.1 * np.sqrt(np.maximum(self.sequence.evidence_count, 1))) + .2 * d
        np.testing.assert_allclose(after.switch_probability, np.clip(ndtr(z), 1e-10, 1 - 1e-10), atol=1e-12)

    def test_g_scales_first_trial_evidence_and_update_is_clipped_change(self):
        data = self.trials.copy()
        data.loc[0, ['reward', 'actor_choice', 'touched_polls']] = [0, 1, 4]
        seq = prepare_sequence(data, 'example', 'Observer')
        before = predict(seq, replace(self.parameters, g=.2))
        after = predict(seq, replace(self.parameters, g=.4))
        self.assertAlmostEqual(after.belief_post.iloc[0], 2 * before.belief_post.iloc[0])
        np.testing.assert_allclose(after.belief_update, after.belief_post - after.belief_prior)

    def test_all_role_history_and_session_resets_are_retained(self):
        observer = predict(self.sequence, replace(self.parameters, gamma=0))
        actor_seq = prepare_sequence(self.trials, 'example', 'Actor')
        actor = predict(actor_seq, replace(self.parameters, gamma=0))
        self.assertEqual(len(observer), len(self.trials))
        np.testing.assert_array_equal(observer.belief_post, actor.belief_post)
        np.testing.assert_array_equal(observer.belief_prior[self.sequence.reset], 0)
        self.assertTrue(self.sequence.data.role[~self.sequence.mask].eq('Actor').any())
        # Changing labels outside the role mask cannot alter the fitting objective.
        changed = replace(self.sequence, target=np.where(self.sequence.mask, self.sequence.target,
                                                         1 - self.sequence.target))
        a, ag = objective(self.parameters.theta(), self.sequence)
        b, bg = objective(self.parameters.theta(), changed)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(ag, bg)

    def test_original_targets_survive_filtering_and_missing_future_is_not_zero(self):
        provided = self.trials.copy()
        provided['actual_switch_next'] = 1.
        provided.loc[0, 'actual_switch_next'] = np.nan
        seq = prepare_sequence(provided, 'example', 'Observer')
        self.assertTrue(np.isnan(seq.data.actual_switch_next.iloc[0]))
        self.assertTrue(seq.data.actual_switch_next.iloc[1:].eq(1).all())
        seq = prepare_sequence(self.trials.drop(index=1), 'example', 'Observer')
        self.assertTrue(np.isnan(seq.data.actual_switch_next.iloc[0]))
        self.assertFalse(seq.mask[0])
        self.assertTrue(seq.data.groupby('source_file').tail(1).actual_switch_next.isna().all())

    def test_fit_reduces_nll_and_actor_gamma_is_zero(self):
        for role in ('Actor', 'Observer'):
            seq = prepare_sequence(self.trials, 'example', role)
            initial = IBUParameters()
            starting_nll = objective(initial.theta(), seq)[0]
            params, nll, diagnostics = fit(seq, n_starts=2, initial=initial)
            self.assertLessEqual(nll, starting_nll + 1e-6)
            self.assertTrue(any(row['accepted'] for row in diagnostics))
            self.assertAlmostEqual(nll, objective(params.theta(), seq)[0])
            if role == 'Actor':
                self.assertEqual(params.gamma, 0.)


if __name__ == '__main__':
    unittest.main()
