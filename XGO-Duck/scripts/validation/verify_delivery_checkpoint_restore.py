"""Restore the delivered policy, value network and Adam state on CPU."""

from hashlib import file_digest
import json
from pathlib import Path

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from walk_backward_value import SharedBackwardValue


ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT/'artifacts/delivery'
OUTPUT = ROOT/'records/reports/full-motion-training-plan/checkpoint-restore.json'


def rsl_model(saved, observation):
    weights = [v for k,v in saved.items() if k.startswith('mlp.') and k.endswith('.weight')]
    batch = TensorDict({observation: torch.zeros(1, weights[0].shape[1])}, batch_size=[1])
    distribution = (dict(class_name='GaussianDistribution', init_std=.1, std_type='scalar')
                    if 'distribution.std_param' in saved else None)
    model = MLPModel(batch, {observation: [observation]}, observation, weights[-1].shape[0],
                     hidden_dims=[w.shape[0] for w in weights[:-1]], activation='elu',
                     obs_normalization='obs_normalizer._mean' in saved, distribution_cfg=distribution)
    return model, batch


def restore(module, state):
    module.load_state_dict(state, strict=True)
    for name, value in module.state_dict().items():
        assert torch.isfinite(value).all(), name
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    module.eval()


def restore_optimizer(parameters, state):
    optimizer = torch.optim.Adam(parameters)
    optimizer.load_state_dict(state)
    actual = optimizer.state_dict()
    assert actual['param_groups']==state['param_groups']
    assert actual['state'].keys()==state['state'].keys() and actual['state']
    for key, tensors in actual['state'].items():
        for name, value in tensors.items():
            torch.testing.assert_close(value, state['state'][key][name], rtol=0, atol=0)
            assert torch.isfinite(value).all()
    for parameter, slots in optimizer.state.items():
        assert slots['exp_avg'].shape==slots['exp_avg_sq'].shape==parameter.shape
    return dict(parameter_slots=len(actual['param_groups'][0]['params']), populated_slots=len(actual['state']))


def verify(path, digest):
    with path.open('rb') as handle:
        assert file_digest(handle, 'sha256').hexdigest()==digest
    data = torch.load(path, map_location='cpu', weights_only=True)
    actor_state, critic_state = data['actor_state_dict'], data['critic_state_dict']
    actor, actor_input = rsl_model(actor_state, 'actor')
    if 'input_center' in critic_state:
        critic, critic_input = SharedBackwardValue(0, 'cpu'), torch.zeros(1, 77)
    else:
        critic, critic_input = rsl_model(critic_state, 'critic')
    restore(actor, actor_state)
    restore(critic, critic_state)
    actions, values = actor(actor_input), critic(critic_input)
    assert actions.shape==(1,14) and values.shape==(1,1)
    assert torch.isfinite(actions).all() and torch.isfinite(values).all()
    if 'optimizer_state_dict' in data:
        optimizers = dict(shared=restore_optimizer([*actor.parameters(),*critic.parameters()], data['optimizer_state_dict']))
    else:
        optimizers = dict(actor=restore_optimizer(actor.mlp.parameters(), data['actor_optimizer_state_dict']),
                          critic=restore_optimizer(critic.parameters(), data['critic_optimizer_state_dict']))
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=digest, optimizers=optimizers,
        completed_updates=int(data['completed_updates']) if 'completed_updates' in data else None,
        saved_iteration_index=int(data['iter']) if 'iter' in data else None,
        rng_fields=sorted(name for name in data if name.endswith('_rng')))


def main():
    manifest = json.loads((DELIVERY/'key-models.json').read_text(encoding='utf-8'))
    torch.set_num_threads(1)
    with torch.no_grad():
        results = [verify(DELIVERY/item['file'], item['sha256'])
                   for item in manifest['models'] if item['file'].endswith('.pt')]
    assert len(results)==8 and not torch.cuda.is_initialized()
    OUTPUT.write_text(json.dumps(dict(status='verified-cpu-model-and-adam-restore', checkpoint_count=len(results),
        learning_updates=0, physical_substeps=0, checkpoints=results), indent=2)+'\n', encoding='utf-8')
    print('DELIVERY_CHECKPOINT_RESTORE_VERIFIED', len(results), OUTPUT.relative_to(ROOT), flush=True)


if __name__=='__main__':
    main()
