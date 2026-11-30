""" Skill inference task.
    The current version is updated version from the (semi-)final version.
    Point of update is 'joystick position tracking' for the observer.
    Previously, the observer agent vanished and could not track.
        However, it would be nice to see whether physical imitation helps 
            observational learning (i.e., tracking latent contingencies).

    There can be a fake agent that seems not getting any control, 
        but real observer agent changes its color and can be tracked.
"""
#pylint: disable=import-error, no-name-in-module

import numpy as np

from moog import action_spaces
from moog import observers
from moog import physics as physics_lib
from moog import game_rules
from moog import tasks

from . import game_rules_social as custom_game_rules
from . import state_initializers_social as custom_state_initializers

def get_config(agent_idx,
               trial_idx,
               prev_trans_tr,
               transition_tr,
               p_transition,
               probs,           
               poll_distance,
               drift_vel,
               n_gates,
               t_end,
               height_threshold
               ):
    """Get environment config."""
    pd_time = 3+1 # frames for photodiode
    fixate_t = 45+1 # +1 for missing first frame in both display and logs.
    hold_choice_t = 45 
    end_vis_t = 60
    end_invis_t = 12
    ############################################################################
    # Sprite initialization
    ############################################################################

    # Agent factors
    agent_0_factors = dict(
        scale=0.05,
        c0=0.22,
        c1=0.8,
        c2=1.,
        mass=np.inf,
    )

    agent_1_factors = dict(
        scale=0.05,
        c0=0.22,
        c1=0.8,
        c2=1.,
        mass=np.inf,
    )

    # Make opacity=0 for the initial choice period.
    #   Then see who is observer, and make the color identical to observer.
    fake_agent = dict(
        scale=0.05,
        c0=0.,
        c1=0.,
        c2=1.,
        mass=np.inf,
        opacity=0,
    )

    # Choice factors
    choice_factors = dict(
        y=0.5,
        shape='square',
        scale=0.2,
        aspect_ratio=2.,
        c0=0.,
        c1=1.,
        c2=1.,
    )

    poll_factors = dict(
        scale=0.08,
        shape='circle',
        c0=0.,
        c1=0.,
        c2=0.5,
        opacity=0,
    )

    valid_cue = dict(
        y=0.5,
        shape='square',
        scale=0.1,
        aspect_ratio=1.,
        c0=0.125,
        c1=0.25,
        c2=0.5
    )

    invalid_cue = dict(
        y=0.5,
        shape='square',
        scale=0.1,
        aspect_ratio=1.,
        c0=0.125,
        c1=0.25,
        c2=0.5 
    )

    # input for pole generator
    y_min = 0.7
    path_length = (n_gates-1) * poll_distance
    y_max = y_min + path_length
    sigma = np.random.choice([0.03, 0.06, 0.09])

    state_initializer = custom_state_initializers.MarkovWorldStateInitializer(
                            agent_0_factors=agent_0_factors,
                            agent_1_factors=agent_1_factors,
                            fake_agent_factors=fake_agent,
                            choice_factors=choice_factors,
                            poll_factors=poll_factors,
                            valid_cue=valid_cue,
                            invalid_cue=invalid_cue,
                            poll_probs=probs,
                            n_polls=n_gates,
                            p_transition=p_transition,
                            y_min = y_min,
                            y_max = y_max,
                            sigma = sigma,
                            trial_idx = trial_idx,
                            agent_idx = agent_idx,
                            prev_trans_tr=prev_trans_tr, 
                            transition_tr=transition_tr,
                            )

    ############################################################################
    # Physics
    ############################################################################

    agent_friction_force = physics_lib.Drag(coeff_friction=0.15)

    asymmetric_collision = physics_lib.Collision(
        elasticity=0.01, symmetric=False, update_angle_vel=False)

    forces = (
        (agent_friction_force, ['agent_0', 'agent_1']),
        (asymmetric_collision, ['agent_0', 'agent_1'], ['walls']),
    )

    physics = physics_lib.Physics(
        *forces,
        updates_per_env_step=1
    )

    ############################################################################
    # Task
    ############################################################################

    def _reward_condition(s_agent, s_poll, meta_state):
        return meta_state['reward_happened']
    poll_task = tasks.ContactReward(
        reward_fn=lambda s_agent, s_poll: 1.,
        layers_0=['agent_0', 'agent_1'],
        layers_1=['agent_0', 'agent_1'],
        condition=_reward_condition,
    )
    def _should_reset(state, meta_state):
        del state
        return meta_state['trial_end']
    reset_task = tasks.Reset(
        condition=_should_reset,
        steps_after_condition=end_invis_t,
    )

    task = tasks.CompositeTask(poll_task, reset_task, timeout_steps=t_end)

    ############################################################################
    # Action space
    ############################################################################

    action_space = action_spaces.Composite(
        eye=action_spaces.SetPosition(action_layers=('eye',), inertia=0.),
        agent_0=action_spaces.Joystick(
            scaling_factor=0.011,
            action_layers='agent_0',
            control_velocity=True,
            constrained_lr=True,
            ),
        agent_1=action_spaces.Joystick(
            scaling_factor=0.011,
            action_layers='agent_1',
            control_velocity=True,
            constrained_lr=True,
            ),
    )

    ############################################################################
    # Observer
    ############################################################################
    image_size = 512
    observer = observers.PILRenderer(
        image_size=(image_size, image_size),
        anti_aliasing=1,
        color_to_rgb='hsv_to_rgb',
    )

    ############################################################################
    # Game rule
    ############################################################################

    ########################### fixation Phase #################################
    def _photodiodeON(s):
        s.opacity = 255
    photodiode_on = game_rules.ModifySprites(('photodiode'), _photodiodeON)
    set_trial_start = game_rules.UpdateMetaStateValue('trial_start',True)
    set_trial_start_off = game_rules.UpdateMetaStateValue('trial_start',False)

    def _photodiodeOFF(s):
        s.opacity = 0
    photodiode_off = game_rules.ModifySprites(('photodiode'), _photodiodeOFF)
    delayed_off = game_rules.DelayedRule(
        steps_until_start=int(pd_time),
        rules = [photodiode_off,set_trial_start_off])

    convert_to_choice = custom_game_rules.ConvertToChoice()
    into_choice = game_rules.DelayedRule(
        steps_until_start=int(fixate_t),
        rules = [convert_to_choice])

    def _end_fixation_phase(state, meta_state):
        del meta_state
        agent = state['agent_0'][0]
        return agent.metadata['stage'] == 'choice'

    fixation_phase = game_rules.Phase(
        one_time_rules=[photodiode_on,set_trial_start],
        continual_rules=[delayed_off, into_choice], 
        end_condition=_end_fixation_phase,
        name='fixation')

    ########################### choice Phase ###################################
    # Recolor both agents to their own colors.
    recolor_both_agent = custom_game_rules.RecolorBothAgent()

    def _unglue(s):
        s.mass = 1
    unglue_agents = game_rules.ModifySprites(('agent_0', 'agent_1'), _unglue)

    touch_choice = custom_game_rules.TouchChoice()

    def _end_choice_phase(state, meta_state):
        del state
        return meta_state['hold_choice']

    choice_phase = game_rules.Phase(
        one_time_rules= [recolor_both_agent, unglue_agents],
        continual_rules=[touch_choice],
        end_condition=_end_choice_phase,
        name='choice')

    ####################### hold_choice Phase ##############################
    def _hold_choice(s):
        s.metadata['stage']='navigation'
    hold_choice = game_rules.ModifySprites(('agent_0', 'agent_1'), _hold_choice)
    delay_hold_choice = game_rules.DelayedRule(
        steps_until_start=int(hold_choice_t),
        rules = [hold_choice])

    def _end_hold_phase(state, meta_state):
        del meta_state
        agents = state['agent_0'] + state['agent_1']
        return all(a.metadata['stage'] == 'navigation' for a in agents)

    hold_choice_phase = game_rules.Phase(
        continual_rules=[delay_hold_choice],
        end_condition=_end_hold_phase,
        name='hold_choice',
    )

    ####################### Navigation Phase ###################################

    #   Invisible observer agent: Make fake observer visible - why?
    set_nav_on = custom_game_rules.NavStartOn()
    selective_opaque = custom_game_rules.OpaqueSelective()
    envison_fake = custom_game_rules.EnvisionFake()
    set_poll_prob = custom_game_rules.SetPathAttributesByChoice()
    log_agent_choice = custom_game_rules.LogAgentChoice()
    position_agent_path_start = custom_game_rules.PositionAgentPathStart()
    change_wall_range = custom_game_rules.ChangeWallRange()
    choices_vanish = game_rules.VanishByFilter('choices', lambda s: True)
    valid_vanish = game_rules.VanishByFilter('valid', lambda s: True)
    invalid_vanish = game_rules.VanishByFilter('invalid', lambda s: True)
    
    def _invisible(s):
        s.opacity = 0
    poll_vanish = game_rules.ModifySprites(
        layers=['polls'], modifier=_invisible, 
        filter_fn=lambda s: s.y < height_threshold)
    
    def _begin_drift(s):
        s.opacity = 255
        s.velocity = np.array([0., drift_vel]) # token speed
    begin_drift = game_rules.ModifySprites('polls', _begin_drift)

    # continual game rules
    reward_generator = custom_game_rules.PollRewardGeneration()
    end_navigation = custom_game_rules.EndNavigation()

    navigation_phase = game_rules.Phase(
        one_time_rules=[log_agent_choice, set_poll_prob, 
            position_agent_path_start, change_wall_range,
            choices_vanish, valid_vanish,invalid_vanish,
            selective_opaque, envison_fake,
            unglue_agents, begin_drift, set_nav_on],
        continual_rules=[reward_generator,poll_vanish,end_navigation],
        end_condition=lambda state, meta_state: meta_state['navigation_end'],
        name='navigation')

    ########################### Reward Phase ###################################
    def _change_agent_color(s):
        if s.metadata['rewarded']:
            s.c0 = 0.08
            s.c1 = 1
            s.c2 = 0.5
    color_agent = game_rules.ModifySprites(
        layers=['agent_0','agent_1'],
        modifier=_change_agent_color)

    def _stop_drift(s):
        s.velocity = np.array([0., 0.])
    stop_drift = game_rules.ModifySprites(
        layers=['polls'],
        modifier=_stop_drift)

    def _glue_agent(s):
        s.mass = np.inf
    glue_agent = game_rules.ModifySprites(
        layers=['agent_0', 'agent_1'],
        modifier=_glue_agent)

    turnoffNav = game_rules.UpdateMetaStateValue('navigation',False)

    emit_reward = game_rules.ConditionalRule(
        condition=lambda state,meta_state: meta_state['reward_allowed'],
        rules=[game_rules.UpdateMetaStateValue('reward_happened',True)]
    )
    delay_emit_reward = game_rules.DelayedRule(
        steps_until_start=3,
        rules = [emit_reward]
    )

    convert_to_empty= custom_game_rules.ConvertToEmpty()
    delay_empty_stage = game_rules.DelayedRule(
        steps_until_start=int(end_vis_t-1),
        rules = [convert_to_empty])

    reward_phase = game_rules.Phase(
        one_time_rules=[color_agent, stop_drift, glue_agent,turnoffNav],
        continual_rules = [delay_emit_reward,delay_empty_stage],
        end_condition=lambda state, meta_state: meta_state['empty_stage'],
        name='reward')

    ############################ Empty Phase ###################################
    # Empty phase: remains but only 1 frame to erase the scene and log.
    def _opaque_agent(s):
        s.opacity = 0
    invisible_agent = game_rules.ModifySprites(
        layers=['agent_0', 'fake_agent', 'polls', 'walls'], 
        modifier=_opaque_agent)

    convert_to_end = custom_game_rules.ConvertToEndTrial()

    empty_phase = game_rules.Phase(
        one_time_rules=[invisible_agent, convert_to_end],
        name='empty')

    phase_sequence = game_rules.PhaseSequence(
        fixation_phase, choice_phase, hold_choice_phase, 
        navigation_phase, reward_phase, empty_phase,
        meta_state_phase_name_key='phase')

    def _increment_tstep(meta_state):
        meta_state['tstep'] += 1
    update_rule = game_rules.ModifyMetaState(_increment_tstep)

    ############################################################################
    # Final config
    ############################################################################

    config = {
        'state_initializer': state_initializer.state_initializer,
        'physics': physics,
        'task': task,
        'action_space': action_space,
        'observers': {'image': observer},
        'game_rules': (phase_sequence,update_rule),
        'meta_state_initializer': state_initializer.meta_state_initializer,
    }
    return config 
