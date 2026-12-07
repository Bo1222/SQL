from e1_alignment.rebuild.convergence import assess_loss_plateau, can_extend_epoch_budget


def test_loss_plateau_requires_history_and_rejects_clear_improvement():
    assert not assess_loss_plateau([1, .9, .8, .7, .6])['plateau']
    assert not assess_loss_plateau([1, .9, .8, .7, .6, .5])['plateau']


def test_loss_plateau_accepts_flat_and_rejects_trend():
    assert assess_loss_plateau([.2] * 6)['plateau']
    assert not assess_loss_plateau([.2, .21, .22, .23, .24, .25])['plateau']


def test_plateau_does_not_accept_just_one_stable_window():
    assert not assess_loss_plateau([2.0, .2, .2, .2, .2, .2])['plateau']


def test_resume_can_extend_only_an_unchanged_constant_lr_schedule():
    assert can_extend_epoch_budget({'epochs': 100, 'constant_lr': True}, 200, True)
    assert not can_extend_epoch_budget({'epochs': 100, 'constant_lr': True}, 50, True)
    assert not can_extend_epoch_budget({'epochs': 100, 'constant_lr': False}, 200, True)
    assert not can_extend_epoch_budget({'epochs': 100, 'constant_lr': True}, 200, False)
