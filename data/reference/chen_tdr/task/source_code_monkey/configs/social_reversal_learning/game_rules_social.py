"""Custom game rules."""

import numpy as np
from moog import game_rules

class ConvertToChoice(game_rules.AbstractRule):
    def __init__(self,
                 agent_0_layer='agent_0'):
        """Constructor."""
        self._agent_0 = agent_0_layer

    def step(self, state, meta_state):
        meta_state['choice_stage']=True
        agent_0 = state[self._agent_0][0]
        agent_0.metadata['stage'] = 'choice'

class ConvertToEmpty(game_rules.AbstractRule):
    def __init__(self):
        """Constructor."""

    def step(self, state, meta_state):
        meta_state['empty_stage'] = True

class ConvertToEndTrial(game_rules.AbstractRule):
    def __init__(self,
                 agent_0_layer='agent_0'):
        """Constructor."""
        self._agent_0 = agent_0_layer

    def step(self, state, meta_state):
        meta_state['empty_stage']=False
        meta_state['trial_end']=True
        agent_0 = state[self._agent_0][0]
        agent_0.metadata['stage'] = 'end_trial'

class TouchChoice(game_rules.AbstractRule):
    def __init__(self,
                 agents_layer=['agent_0', 'agent_1'],
                 choice_layer='choices'):
        """Constructor."""
        self._agents = agents_layer
        self._choice_layer = choice_layer

    def step(self, state, meta_state):
        agent_a0 = state[self._agents[0]][0]
        agent_a1 = state[self._agents[1]][0]
        choices = state[self._choice_layer]

        ovlp_a0 = [agent_a0.overlaps_sprite(c) for c in choices]
        if np.any(ovlp_a0):
            touched_choice = np.argwhere(np.array(ovlp_a0))[0][0]
            choices[touched_choice].metadata['touched'] = True
            agent_a0.mass = np.inf
            agent_a0.metadata['stage'] = 'hold'

        ovlp_a1 = [agent_a1.overlaps_sprite(c) for c in choices]
        if np.any(ovlp_a1):
            touched_choice = np.argwhere(np.array(ovlp_a1))[0][0]
            choices[touched_choice].metadata['touched'] = True
            agent_a1.mass = np.inf
            agent_a1.metadata['stage'] = 'hold'
        
        if agent_a0.metadata['stage'] == 'hold' and \
            agent_a1.metadata['stage'] == 'hold':
            meta_state['choice_stage']=False
            meta_state['hold_choice']=True

class NavStartOn(game_rules.AbstractRule):
    def __init__(self):
        pass

    def step(self, state, meta_state):
        del state
        meta_state['hold_choice']=False
        meta_state['navigation'] = True

class NavStartOff(game_rules.AbstractRule):
    def __init__(self):
        pass

    def step(self, state, meta_state):
        del state
        meta_state['navigation'] = False

class PollRewardGeneration(game_rules.AbstractRule):
    """Allocate reward based on poll_prob."""

    def __init__(self,
                 agent_0_layer='agent_0',
                 agent_1_layer='agent_1',
                 poll_layer='polls'):
        """Constructor."""
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer
        self._poll_layer = poll_layer

    def step(self, state, meta_state):
        if state[self._agent_0][0].metadata['passive']:
            agent = state[self._agent_1][0]
        else:
            agent = state[self._agent_0][0]
        polls = state[self._poll_layer]

        ovlp = [agent.overlaps_sprite(p) for p in polls]
        meta_state['last_poll_id'] = meta_state['total_polls']
        if np.any(ovlp) : # agent.overlaps_sprite(path):
            touched_poll_ind = np.argwhere(np.array(ovlp))[0][0]
            meta_state['last_poll_id'] = polls[touched_poll_ind].metadata['id']
            
            if polls[touched_poll_ind].metadata['touched']==False:
                polls[touched_poll_ind].metadata['touched'] = True
                polls[touched_poll_ind].c0 = 0.33
                polls[touched_poll_ind].c1 = 1.
                polls[touched_poll_ind].c2 = 0.5                
                reward = np.random.binomial(1, meta_state['poll_prob'])
                if reward == 1.:
                    polls[touched_poll_ind].metadata['rewarded'] = True
                    meta_state['reward_allowed'] = True
                    meta_state['navigation'] = False
                    meta_state['navigation_end']=True
                    agent.metadata['rewarded'] = True
            meta_state['touched_polls'] = np.sum(
                [p.metadata['touched']==True for p in polls])

class SetPathAttributesByChoice(game_rules.AbstractRule):
    """Set the internal poll probability of the polls based on choice."""

    def __init__(self,
                 agent_0_layer='agent_0',
                 agent_1_layer='agent_1',
                 choice_layer='choices',
                 poll_layer='polls'):
        """Constructor."""
        self._poll_layer = poll_layer
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer
        self._choice_layer = choice_layer

    def step(self, state, meta_state):
        if state[self._agent_0][0].metadata['passive']:
            agent = state[self._agent_1][0]
        else:
            agent = state[self._agent_0][0]
        polls = state[self._poll_layer]
        choices = state[self._choice_layer]

        if not choices:
            raise ValueError(
                'There are no sprites in layer {}. Cannot set lambda of path'.format(
                    self._choice_layer))

        agent_choice_dists = [
            np.linalg.norm(agent.position - x.position) for x in choices]
        choice_index = np.argmin(agent_choice_dists)

        poll_prob = choices[choice_index].metadata['poll_prob']
        meta_state['poll_prob'] = poll_prob
        choice_x = choices[choice_index].position[0]
        
        for p in polls:
            p.metadata['poll_prob'] = poll_prob
            p.position = p.position + np.array([choice_x, 0])

class LogAgentChoice(game_rules.AbstractRule):
    """Log the choice of agent to meta_state."""

    def __init__(self,
                 agents_layer=['agent_0', 'agent_1'],
                 choice_layer='choices'):
        """Constructor."""
        self._agents_layer = agents_layer
        self._choice_layer = choice_layer

    def step(self, state, meta_state):
        choices = state[self._choice_layer]

        if not choices:
            raise ValueError(
                'There are no sprites in layer {}. Cannot set lambda of '
                'path'.format(self._choice_layer))

        for agent_layer in self._agents_layer:
            agent = state[agent_layer][0]
            if not agent.metadata['passive']:
                agent_choice_dists = [
                    np.linalg.norm(agent.position - x.position) for x in choices]
                choice_index = np.argmin(agent_choice_dists)

                if choices[choice_index].position[0] == np.min(np.array([x.position[0] for x in choices])):
                    meta_state['choice'] = 'L'
                    agent.metadata['choice'] = 'L'
                else:
                    meta_state['choice'] = 'R'
                    agent.metadata['choice'] = 'R'
            else:
                agent_choice_dists = [
                    np.linalg.norm(agent.position - x.position) for x in choices]
                choice_index = np.argmin(agent_choice_dists)

                if choices[choice_index].position[0] == np.min(np.array([x.position[0] for x in choices])):
                    meta_state['choice_passive'] = 'L'
                    agent.metadata['choice'] = 'L'
                else:
                    meta_state['choice_passive'] = 'R'
                    agent.metadata['choice'] = 'R'

class PositionAgentPathStart(game_rules.AbstractRule):
    """ Position agent at the start of the path. 
        This version has specificity.
            - Actor agent is identical to previous version.
            - Invisible observer agent goes to bottom of the screen.
            - Visible fake agent remains choice position.
    """

    def __init__(self,
                 agents_layer=['agent_0', 'agent_1'],
                 fake_agent_layer='fake_agent',
                 choice_layer='choices'):
        """Constructor."""
        self._agents_layer = agents_layer
        self._fake_agent_layer = fake_agent_layer
        self._choice_layer = choice_layer

    def step(self, state, meta_state):
        del meta_state
        choices = state[self._choice_layer]
        if not choices:
            raise ValueError(
                'There are no sprites in layer {}. Cannot set lambda of '
                'path'.format(self._choice_layer))
        fake_agent = state[self._fake_agent_layer][0]
        for agent_layer in self._agents_layer:
            agent = state[agent_layer][0]
            agent_choice_dists = [
                np.linalg.norm(agent.position - x.position) for x in choices]
            choice_index = np.argmin(agent_choice_dists)
            choice_x = choices[choice_index].position[0]
            if agent.metadata['passive']:
                agent.position = np.array([choice_x, 0.05])
                # Change fake agent's position as well.
                fake_agent.position = np.array([choice_x, 0.2])
            else:
                agent.position = np.array([choice_x, 0.375])           

class EnvisionFake(game_rules.AbstractRule):
    def __init__(self,
                 fake_agent_layer='fake_agent',
                 agent_0_layer='agent_0',
                 agent_1_layer='agent_1'):
        """ Constructor.
            Make fake agent visible, and color according to passiveness.
        """
        self._agent_f = fake_agent_layer
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer

    def step(self, state, meta_state):
        del meta_state
        if state[self._agent_0][0].metadata['passive']:
            state[self._agent_f][0].c0 = state[self._agent_0][0].c0
            state[self._agent_f][0].c1 = state[self._agent_0][0].c1
            state[self._agent_f][0].c2 = state[self._agent_0][0].c2
        elif state[self._agent_1][0].metadata['passive']:
            state[self._agent_f][0].c0 = state[self._agent_1][0].c0
            state[self._agent_f][0].c1 = state[self._agent_1][0].c1
            state[self._agent_f][0].c2 = state[self._agent_1][0].c2
        state[self._agent_f][0].opacity=255

class OpaqueSelective(game_rules.AbstractRule):
    def __init__(self,
                 agent_0_layer='agent_0',
                 agent_1_layer='agent_1'):
        """Constructor."""
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer

    def step(self, state, meta_state):
        del meta_state
        if state[self._agent_0][0].metadata['passive']:
            state[self._agent_0][0].opacity = 0
        elif state[self._agent_1][0].metadata['passive']:
            state[self._agent_1][0].opacity = 0
        else:
            raise ValueError('Neither agent is passive. Something is wrong.')

class RecolorBothAgent(game_rules.AbstractRule):
    def __init__(self,
                 agent_0_layer='agent_0', #,
                 agent_1_layer='agent_1'):
        """Constructor."""
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer

    def step(self, state, meta_state):
        del meta_state
        # Lalo's : light red. [.8,.4,.4]
        # Offenbach's color: light green. [.4,.4,.8]

        # on the left
        state[self._agent_0][0].c0 = 0.4
        state[self._agent_0][0].c1 = 0.4
        state[self._agent_0][0].c2 = 0.8
        # on the right
        state[self._agent_1][0].c0 = 0.8
        state[self._agent_1][0].c1 = 0.4
        state[self._agent_1][0].c2 = 0.4        

class UnglueSelective(game_rules.AbstractRule):
    """ In current version, do not glue any subjects. """
    def __init__(self,
                 agent_0_layer='agent_0',
                 agent_1_layer='agent_1'):
        """Constructor."""
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer

    def step(self, state, meta_state):
        del meta_state
        if state[self._agent_0][0].metadata['passive']:
            state[self._agent_1][0].mass = 1
        elif state[self._agent_1][0].metadata['passive']:
            state[self._agent_0][0].mass = 1
        else:
            raise ValueError('Neither agent is passive. Something is wrong.')

class UnglueAll(game_rules.AbstractRule):
    """ In current version, do not glue any subjects. """
    def __init__(self,
                 agent_0_layer='agent_0',
                 agent_1_layer='agent_1'):
        """Constructor."""
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer

    def step(self, state, meta_state):
        del meta_state
        state[self._agent_0][0].mass = 1
        state[self._agent_1][0].mass = 1

class VanishPassiveAgent(game_rules.AbstractRule):
    """ Vanished the passive agent."""

    def __init__(self,
                 agent_0_layer='agent_0', #,
                 agent_1_layer='agent_1'):
        """Constructor."""
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer

    def step(self, state, meta_state):
        del meta_state
        if state[self._agent_0][0].metadata['passive']:
            state[self._agent_0] = []
            print('agent 0 is vanished')
        elif state[self._agent_1][0].metadata['passive']:
            print('agent 1 is vanished')
            state[self._agent_1] = []
        else:
            raise ValueError('Neither agent is passive. Something is wrong.')

class ChangeWallRange(game_rules.AbstractRule):
    def __init__(self,
                 agent_0_layer='agent_0',
                 agent_1_layer='agent_1',
                 choice_layer='choices',
                 wall_layer='walls'):
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer
        self._choice_layer = choice_layer
        self._wall_layer = wall_layer

    def step(self, state, meta_state):
        del meta_state
        # agent = (state[self._agent_0] + state[self._agent_1])[0]
        if state[self._agent_0][0].metadata['passive']:
            agent = state[self._agent_1][0] #(state[self._agent_0] + state[self._agent_1])[0]
        else:
            agent = state[self._agent_0][0]
        choices = state[self._choice_layer]

        if not choices:
            raise ValueError(
                'There are no sprites in layer {}. Cannot set lambda of path'.format(
                    self._choice_layer))

        agent_choice_dists = [
            np.linalg.norm(agent.position - x.position) for x in choices]
        choice_index = np.argmin(agent_choice_dists)
        choice_x = choices[choice_index].position[0]

        # Block going to the other side by expanding the wall.
        if choice_x > 0.5:
            state[self._wall_layer][0].vertices[0][0] = 0.325
            state[self._wall_layer][0].vertices[1][0] = 0.325
        elif choice_x < 0.5:
            state[self._wall_layer][1].vertices[2][0] = 0.725
            state[self._wall_layer][1].vertices[3][0] = 0.725

class EndNavigation(game_rules.AbstractRule):
    """Check whether the last poll was touched.
        Training procedure: not probabilistic, but deterministic.

        Think about the case where monkey gets zero targets."""

    def __init__(self,
                 agent_0_layer='agent_0',
                 agent_1_layer='agent_1',
                 poll_layer='polls'):
        """Constructor."""
        self._agent_0 = agent_0_layer
        self._agent_1 = agent_1_layer
        self._poll_layer = poll_layer
        self._end_pos = False

    def step(self, state, meta_state):
        agent_0 = state[self._agent_0][0]
        agent_1 = state[self._agent_1][0]
        poll = state[self._poll_layer][-1]

        # Y position of last poll become smaller than agent
        end_pos_0 = (agent_0.position[1] > poll.position[1]+0.05)
        end_pos_1 = (agent_1.position[1] > poll.position[1]+0.05)
        end_pos = end_pos_0 or end_pos_1
        if end_pos:
            meta_state['navigation_end'] = True
        
        # Last pole touch
        if poll.metadata['touched']:
            meta_state['navigation'] = False
            meta_state['navigation_end'] = True

class EndTrial(game_rules.AbstractRule):
    def __init__(self, 
                 agent_0='agent_0',
                 agent_1='agent_1'):
        """Constructor."""
        self._agent_0 = agent_0

    def step(self, state, meta_state):
        del state
        if meta_state['navigation_end'] == True:
            meta_state['navigation_end'] = False
            meta_state['trial_end'] = True