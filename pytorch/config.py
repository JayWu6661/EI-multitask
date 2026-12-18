"""Configuration and default hyperparameters (PyTorch version)."""

from __future__ import division
import numpy as np
import task


def get_default_hp(ruleset):
    """Get a default hp.  Identical to the TF original.

    Returns:
        hp : a dictionary containing training hyperparameters
    """
    num_ring = task.get_num_ring(ruleset)
    n_rule = task.get_num_rule(ruleset)

    n_eachring = 32
    n_input = 1 + num_ring * n_eachring + n_rule
    n_output = n_eachring + 1
    hp = {
        'batch_size_train': 64,
        'batch_size_test': 512,
        'in_type': 'normal',
        'rnn_type': 'LeakyRNN',
        'use_separate_input': False,
        'loss_type': 'lsq',
        'optimizer': 'adam',
        'activation': 'relu',
        'tau': 100,
        'dt': 20,
        'alpha': 0.2,
        'rng': None,  # will be set by caller (np.random.RandomState)
        'sigma_rec': 0.05,
        'sigma_x': 0.01,
        'w_rec_init': 'randortho',
        'l1_h': 0,
        'l2_h': 0,
        'l1_weight': 0,
        'l2_weight': 0,
        'l2_weight_init': 0,
        'p_weight_train': None,
        'target_perf': 1.,
        'n_eachring': n_eachring,
        'num_ring': num_ring,
        'n_rule': n_rule,
        'rule_start': 1 + num_ring * n_eachring,
        'n_input': n_input,
        'n_output': n_output,
        'n_rnn': 256,
        'ruleset': ruleset,
        'save_name': 'test',
        'learning_rate': 0.001,
        'c_intsyn': 0,
        'ksi_intsyn': 0,
    }

    return hp
