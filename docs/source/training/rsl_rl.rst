.. _rsl_rl:

Training with RSL-RL
====================

mjlab uses `RSL-RL <https://github.com/leggedrobotics/rsl_rl>`_ for on-policy
reinforcement learning. The integration has three parts: a **task registry**
that bundles environment and training configs under a single name, a
**VecEnv wrapper** that adapts mjlab environments to the interface RSL-RL
expects, and a set of **configuration dataclasses** that control the training
run.


Task registry
-------------

Every task in mjlab is a pair: an environment configuration
(``ManagerBasedRlEnvCfg``) and a training configuration
(``RslRlOnPolicyRunnerCfg``). The task registry maps a string name to this
pair so that training can be launched by name from the CLI.

Tasks are registered by calling ``register_mjlab_task`` in the task's
``__init__.py``:

.. code-block:: python

    from mjlab.tasks.registry import register_mjlab_task
    from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

    from .env_cfgs import unitree_g1_rough_env_cfg, unitree_g1_flat_env_cfg
    from .rl_cfg import unitree_g1_ppo_runner_cfg

    register_mjlab_task(
      task_id="Mjlab-Velocity-Rough-Unitree-G1",
      env_cfg=unitree_g1_rough_env_cfg(),
      play_env_cfg=unitree_g1_rough_env_cfg(play=True),
      rl_cfg=unitree_g1_ppo_runner_cfg(terrain="rough"),
      runner_cls=VelocityOnPolicyRunner,
    )

Each registration takes:

- ``task_id``: a unique name following the convention
  ``Mjlab-{Category}-{Terrain}-{Robot}``
- ``env_cfg``: the ``ManagerBasedRlEnvCfg`` used for training
- ``play_env_cfg``: a variant with randomization disabled and episode length
  set to infinity, used for evaluation
- ``rl_cfg``: the ``RslRlOnPolicyRunnerCfg`` with PPO hyperparameters and
  network architecture
- ``runner_cls``: an optional custom runner class (defaults to
  ``MjlabOnPolicyRunner``)

All task packages under ``src/mjlab/tasks/`` are auto-discovered at import
time, so adding a new task only requires creating the config package and
calling ``register_mjlab_task``.


Training and playback
---------------------

**Launching a training run:**

.. code-block:: bash

    uv run train Mjlab-Velocity-Flat-Unitree-G1 --num-envs 4096

The task name is the first positional argument. The entire configuration
hierarchy (environment, scene, rewards, PPO hyperparameters, etc.) is
exposed as CLI flags through `tyro <https://brentyi.github.io/tyro/>`_.
Every field in ``ManagerBasedRlEnvCfg`` and ``RslRlOnPolicyRunnerCfg`` can
be overridden from the command line using dot-separated paths:

.. code-block:: bash

    uv run train Mjlab-Velocity-Flat-Unitree-G1 \
        --num-envs 4096 \
        --agent.max-iterations 10000 \
        --agent.algorithm.learning-rate 3e-4 \
        --env.decimation 2

.. important::

   - **Hyphens, not underscores**: Python field names use underscores
     (``num_envs``), but CLI flags use POSIX-style hyphens (``--num-envs``).
   - **Explicit booleans**: boolean flags require an explicit ``True`` or
     ``False`` value (e.g., ``--agent.resume True``, not ``--agent.resume``).
     This is intentional for compatibility with W&B sweep configs.

To discover available flags, use ``--help`` and pipe through ``grep``:

.. code-block:: bash

    # See all flags.
    uv run train Mjlab-Velocity-Flat-Unitree-G1 --help

    # Search for a specific field.
    uv run train Mjlab-Velocity-Flat-Unitree-G1 --help | grep learning-rate

Some commonly used top-level flags:

``--num-envs``
    Number of parallel simulation environments.

``--gpu-ids``
    GPU indices to use. Pass multiple indices for multi-GPU training (see
    :ref:`distributed-training`), or ``None`` for CPU mode.

``--video``
    Record training rollout videos to ``{log_dir}/videos/train/``.

``--enable-nan-guard``
    Enable NaN detection and state capture (see :ref:`nan-guard`).


**Playing back a trained policy:**

.. code-block:: bash

    # From W&B.
    uv run play Mjlab-Velocity-Flat-Unitree-G1 \
        --wandb-run-path your-entity/mjlab/run-id

    # From a local checkpoint.
    uv run play Mjlab-Velocity-Flat-Unitree-G1 \
        --checkpoint-file logs/rsl_rl/g1_velocity_flat/2025-01-27_14-30-00/model_1000.pt

    # From the last checkpoint of the newest local run.
    uv run play Mjlab-Velocity-Flat-Unitree-G1 --checkpoint-file latest

Key ``play`` arguments:

``--agent``
    Policy mode: ``"trained"`` (default), ``"zero"`` (zero actions), or
    ``"random"`` (uniform random).

``--viewer``
    Viewer backend: ``"native"`` (MuJoCo viewer) or ``"viser"``
    (browser-based).

``--no-terminations``
    Disable termination conditions so the policy runs indefinitely.


VecEnv wrapper
--------------

``RslRlVecEnvWrapper`` adapts a ``ManagerBasedRlEnv`` to RSL-RL's ``VecEnv``
interface. It handles three things:

1. **Observation format**: translates observation dictionaries into the
   ``TensorDict`` format RSL-RL expects.
2. **Done signal**: merges ``terminated`` and ``truncated`` into a single
   ``dones`` tensor. In infinite-horizon tasks, ``extras["time_outs"]`` marks
   truncations without a true termination, so RSL-RL bootstraps only those
   episodes.
3. **Action clipping**: applies optional action clipping when ``clip_actions``
   is set in the runner config.

The wrapper also calls ``env.reset()`` during construction because RSL-RL does
not call reset before beginning rollout collection.

In normal usage you do not interact with the wrapper directly. The training
script handles wrapping automatically.


Configuration
-------------

``RslRlOnPolicyRunnerCfg`` is the top-level training configuration. It groups
runner settings, network architecture (``RslRlModelCfg``), and PPO
hyperparameters (``RslRlPpoAlgorithmCfg``). The following example from the
Unitree G1 velocity task shows a typical configuration:

.. code-block:: python

    from mjlab.rl import (
        RslRlModelCfg,
        RslRlOnPolicyRunnerCfg,
        RslRlPpoAlgorithmCfg,
    )

    def unitree_g1_ppo_runner_cfg(terrain: str = "rough") -> RslRlOnPolicyRunnerCfg:
        return RslRlOnPolicyRunnerCfg(
            actor=RslRlModelCfg(
                hidden_dims=(512, 256, 128),
                activation="elu",
                obs_normalization=True,
            ),
            critic=RslRlModelCfg(
                hidden_dims=(512, 256, 128),
                activation="elu",
                obs_normalization=True,
            ),
            algorithm=RslRlPpoAlgorithmCfg(
                value_loss_coef=1.0,
                use_clipped_value_loss=True,
                clip_param=0.2,
                entropy_coef=0.01,
                num_learning_epochs=5,
                num_mini_batches=4,
                learning_rate=1.0e-3,
                schedule="adaptive",
                gamma=0.99,
                lam=0.95,
                desired_kl=0.01,
                max_grad_norm=1.0,
            ),
            experiment_name=f"g1_velocity_{terrain}",
            save_interval=50,
            num_steps_per_env=24,
            max_iterations=30_000,
        )

All fields have sensible defaults and can be overridden from the command line
(e.g., ``--agent.algorithm.learning-rate 3e-4``). Use ``--help`` to see the
full list of available fields and their defaults.


Checkpoints and logging
-----------------------

Training artifacts are written to:

.. code-block:: text

    logs/rsl_rl/{experiment_name}/{timestamp}/
        model_{iteration}.pt      # policy checkpoints
        {timestamp}.onnx          # exported policy, see "Exporting a policy"
        params/
            env.yaml              # full environment config
            agent.yaml            # full runner config

Checkpoints are saved every ``save_interval`` iterations and uploaded through
the log writer (W&B by default). Set ``upload_model=False`` in the runner
config to disable uploads while keeping metric logging.

.. rubric:: Resuming from a checkpoint

.. code-block:: bash

    uv run train Mjlab-Velocity-Flat-Unitree-G1 \
        --num-envs 4096 \
        --agent.resume True

The runner searches for the most recent run directory under
``logs/rsl_rl/{experiment_name}/`` and loads the highest-numbered checkpoint.
Narrow the search with ``--agent.load-run`` (regex on directory names) and
``--agent.load-checkpoint`` (regex on checkpoint filenames).

``--agent.max-iterations`` controls how many *additional* iterations to run
from the checkpoint. If you are resuming from iteration 11500 with
``--agent.max-iterations 300`` (the default), training will run iterations
11500 through 11800. Set this to the number of new iterations you want.

To resume from a W&B run:

.. code-block:: bash

    uv run train Mjlab-Velocity-Flat-Unitree-G1 \
        --num-envs 4096 \
        --agent.resume True \
        --wandb-run-path your-entity/mjlab/run-id


Exporting a policy
------------------

The velocity, tracking and manipulation runners write the policy to
``{timestamp}.onnx`` on every checkpoint save. The file includes the observation
normalization and, for tracking tasks, the reference motion. Its metadata holds joint
names, PD gains, default joint positions, action scales and observation terms.

For your own task, set ``export_onnx_on_save = True`` in your runner class. The default
metadata needs an entity named ``robot`` and a joint position action named
``joint_pos``. Override ``get_export_metadata()`` to add fields, for example the control
period ``self.env.unwrapped.step_dt``.

`ExecuTorch <https://docs.pytorch.org/executorch/stable/index.html>`_, PyTorch's
solution for deploying models on devices, runs the same policy from C++ without Python.
This script writes the policy of a checkpoint and the metadata to one ``.pte`` file:

.. code-block:: python

    from dataclasses import asdict

    import torch
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner,
    )
    from executorch.exir import to_edge_transform_and_lower

    import mjlab.tasks  # Registers the tasks.
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    task = "Mjlab-Velocity-Flat-Unitree-G1"
    env_cfg = load_env_cfg(task, play=True)
    env_cfg.scene.num_envs = 1
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(env_cfg, device="cpu"))
    runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(load_rl_cfg(task)), device="cpu")
    runner.load("model_1000.pt", load_cfg={"actor": True}, map_location="cpu")

    policy = runner.alg.get_policy().as_onnx().eval()
    program = torch.export.export(policy, policy.get_dummy_inputs())
    to_edge_transform_and_lower(
        program,
        partitioner=[XnnpackPartitioner()],
        constant_methods=runner.get_export_metadata("my-run"),
    ).to_executorch().save("policy.pte")

``uv run --with executorch python export_policy.py`` runs it in a temporary environment
with the PyTorch release that ExecuTorch needs. In the ``.pte`` file, ``forward``
returns the actions, and each metadata field is a method with the same name. In C++,
``module.execute("joint_names")`` returns the joint names. Nested lists become one flat
list.

For a tracking task, also set ``env_cfg.commands["motion"].motion_file``. Unlike the
``.onnx`` file, the ``.pte`` file does not contain the reference motion.


Citation
--------

If you use RSL-RL in your research, consider citing:

.. code-block:: bibtex

    @article{schwarke2025rslrl,
        title={RSL-RL: A Learning Library for Robotics Research},
        author={Schwarke, Clemens and Mittal, Mayank and Rudin, Nikita and Hoeller, David and Hutter, Marco},
        journal={arXiv preprint arXiv:2509.10771},
        year={2025}
    }

.. toctree::
   :maxdepth: 1

   motion_imitation
