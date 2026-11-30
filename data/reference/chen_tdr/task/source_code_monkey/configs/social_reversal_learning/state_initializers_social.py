"""Custom state initializers with permanent properties between trials"""

import numpy as np
import collections
from moog import sprite
from . import poll_generator


class ParentStateInitializer():
    def __init__(self, agent_0_factors, agent_1_factors, fake_agent_factors,
                choice_factors, poll_factors, valid_cue, invalid_cue,
                poll_probs, n_polls, y_min, y_max, sigma, trial_idx, agent_idx):
        self._agent_0_factors = agent_0_factors
        self._agent_1_factors = agent_1_factors
        self._fake_agent_factors = fake_agent_factors
        self._choice_factors = choice_factors
        self._poll_factors = poll_factors
        self._valid_cue = valid_cue
        self._invalid_cue = invalid_cue
        self._poll_probs = poll_probs
        self._n_polls = n_polls
        # state=1: left choice is better, state=0: right choice is better
        self.player_name = None
        self._y_min = y_min
        self._y_max = y_max
        self._sigma = sigma
        self._trial_idx = trial_idx
        self._agent_idx = agent_idx

    def _generate_walls(self):
        """ Get wall sprites for two vertical panels.
            Coordinates are hard-coded.
        """
        left_wall = [[0.025, -0.2], [0.025, 2], [-1, 2], [-1, -0.2]]
        right_wall = [[0.975, -0.2], [0.975, 2], [2, 2], [2, -0.2]]
        top_wall = [[-2, 0.025], [-2, -0.2], [2, -0.2], [2, 0.025]]
        bottom_wall = [[-2, 0.975], [-2, 2], [2, 2], [2, 0.975]]
        walls = [sprite.Sprite(shape=np.array(v), x=0, y=0, c0=255, c1=255, c2=255)
            for v in [left_wall, right_wall, top_wall, bottom_wall]]
        return walls

    def state_initializer(self):
        self._trial_idx += 1
        poll_locs = poll_generator.generate_path(
            self._y_min,self._y_max,self._sigma)
        n_segment = np.shape(poll_locs)[0]

        polls = [sprite.Sprite(x=np.clip(poll_locs[i, 0], -0.185, 0.185),
                               y=poll_locs[i, 1],
                               metadata={'poll_prob': 0.,
                                        'touched': False,
                                        'rewarded': False,
                                        'lowest': False,
                                        'angle': 0,
                                        'id': i+1},
                              **self._poll_factors)
                for i in range(n_segment)]

        y1 = np.random.choice([0.375, 0.625], size=(1,))[0]
        y2 = np.setdiff1d([0.375, 0.625], y1)[0]
        agent_0 = sprite.Sprite(
            x=0.5, y=y1, shape='circle', 
            metadata={'stage': 'fixation','rewarded': False},
            **self._agent_0_factors)
        agent_1 = sprite.Sprite(
            x=0.5, y=y2, shape='circle',
            metadata={'stage': 'fixation','rewarded': False}, 
            **self._agent_1_factors)
        fake_agent = sprite.Sprite(
            x=0.5, y=0.1, shape='circle',
            metadata={'stage': 'fixation'}, 
            **self._fake_agent_factors)

        # Choose between the players randomly
        if self._agent_idx == 0:
            self.player_name = 'agent_0'
            print(f"agent 0 turn")
            agent_0.metadata['passive'] = False
            agent_1.metadata['passive'] = True
        elif self._agent_idx == 1:
            self.player_name = 'agent_1'
            print(f"agent 1 turn")
            agent_0.metadata['passive'] = True
            agent_1.metadata['passive'] = False

        # In monkey version, the _poll_probs[0] is always for left,
        # _poll_probs[1] is for always for right.
        choices = [sprite.Sprite(x=0.25,
                            metadata={'poll_prob': self._poll_probs[0]},
                            **self._choice_factors),
                   sprite.Sprite(x=0.75,
                            metadata={'poll_prob': self._poll_probs[1]},
                            **self._choice_factors)]

        ## Locate cue according to poll probability.
        # The array is (valid_cue, invalid_cue)
        if self._poll_probs[0] > self._poll_probs[1]:
            cue_x_pos = np.array([0.25, 0.75])
        else:
            cue_x_pos = np.array([0.75, 0.25])

        valid = [sprite.Sprite(x=cue_x_pos[0],
                               metadata={'touched': False},
                               **self._valid_cue)]
        invalid = [sprite.Sprite(x=cue_x_pos[1],
                                 metadata={'touched': False},
                                 **self._invalid_cue)]

        walls = self._generate_walls()
        
        # Invisible eye sprite and occasional photodiodes
        eye = sprite.Sprite(c0=0, c1=0, c2=0, opacity=0)
        photodiode = sprite.Sprite(c0=1, c1=1, c2=1, 
            x=0.95, y=0.2,  scale=0.05, shape='circle')

        # Need to put the wall the most front for multiplayer
        state = collections.OrderedDict([
              ('polls', polls),
              ('choices', choices),
              ('valid', valid),
              ('invalid', invalid),
              ('agent_0', [agent_0]),
              ('agent_1', [agent_1]),
              ('eye', [eye]),
              ('walls', walls),
              ('fake_agent', [fake_agent]),
              ('photodiode', [photodiode])
              ])

        return state

    def meta_state_initializer(self):
        meta_state = {
            'player_name': self.player_name,
            'left_better': self._poll_probs[0]>self._poll_probs[1],
            'choice': None,
            'choice_passive': None,
            'last_poll_id': 0,
            'trial_start': False,
            'choice_stage': False,
            'hold_choice': False,
            'navigation': False,           
            'navigation_end': False,
            'empty_stage': False,
            'trial_end': False,
            'poll_prob': None,
            'reward_happened': False,
            'reward_allowed': False,
            'touched_polls': 0,
            'total_polls': self._n_polls,
            'trial_end': False,
            'trial_num': self._trial_idx,
            'agent_idx':self._agent_idx,
            'tstep': 0,
        }
        return meta_state


class MarkovWorldStateInitializer(ParentStateInitializer):
    def __init__(self, agent_0_factors, agent_1_factors, fake_agent_factors,
                 choice_factors, poll_factors, valid_cue, invalid_cue, 
                 poll_probs, n_polls, p_transition,
                 y_min, y_max, sigma, 
                 trial_idx, agent_idx, prev_trans_tr, transition_tr):
        super().__init__(agent_0_factors, agent_1_factors, fake_agent_factors,
                         choice_factors, poll_factors, valid_cue, invalid_cue, 
                         poll_probs, n_polls,
                         y_min, y_max, sigma, trial_idx, agent_idx)
        self._p_transition = p_transition
        self._trial_idx = trial_idx
        self._prev_trans_tr = prev_trans_tr
        self._transition_tr = transition_tr

    def state_initializer(self):
        state = super().state_initializer()
        return state
