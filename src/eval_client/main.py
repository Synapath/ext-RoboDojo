import argparse
import importlib
import json
import os
from pathlib import Path

from utils.performance import PROFILE, close_profiled_app
from utils.eval_allocation import effective_num_envs

from isaaclab.app import AppLauncher

from src.eval_client.path_utils import make_run_id, safe_path_component
from src.eval_client.recovery import (
    MAX_INPROC_RESTARTS,
    exit_for_shell_restart,
    restart_or_exit,
)

parser = argparse.ArgumentParser()
parser.add_argument("--task_name", type=str)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments; default from sim YAML.")
parser.add_argument("--service_session", type=str, default="")
parser.add_argument(
    "--env_cfg_type",
    type=str,
    required=True,
    help="config file name for evaluation",
)
parser.add_argument("--device_id", type=int, required=True, help="the device id for current process")
parser.add_argument(
    "--policy_name",
    type=str,
    required=True,
    help="XPolicyLab module name for deployment",
)
parser.add_argument("--port", type=int, required=True, help="the port for the policy WebSocket server")
parser.add_argument(
    "--host",
    type=str,
    default="localhost",
    help="IP address or hostname of the policy server. Defaults to localhost.",
)
parser.add_argument(
    "--protocol",
    choices=("ws",),
    default="ws",
    help=(
        "Env-to-policy transport. 'ws' is the default WebSocket protocol "
        "(msgpack frames over ws://host:port); also set as protocol: ws in deploy.yml."
    ),
)
parser.add_argument(
    "--policy_server_url",
    type=str,
    default="",
    help=(
        "Full WebSocket URL for the policy server (e.g. ws://127.0.0.1:9999). "
        "Built from --host and --port when omitted."
    ),
)
parser.add_argument(
    "--additional_info",
    type=str,
    required=True,
    help="additional information for the evaluation",
)


parser.add_argument("--seed", type=int, required=True, help="policy seed for eval")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Safe to import before AppLauncher: env is a namespace package (no __init__)
# and GLOBAL_CONFIGS only imports os, so this pulls in no app-dependent code.
from env.global_configs import BENCHMARK, ROOT_DIR

task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")

if args_cli.headless:
    args_cli.video = True


class PhysXBrokenError(Exception):
    pass


class PhysXFatalError(Exception):
    pass


def get_monitor():
    return None


def _physx_monitor_needed(task_name) -> bool:
    """Enable the PhysX log monitor only for tasks whose Config declares a
    non-empty `Articulation` section (those bodies trigger the PhysX
    "Invalid PhysX transform" / CUDA failures we recover from). Read with a
    lightweight yaml load before AppLauncher; any failure falls back to
    enabled (fail-safe).
    """
    cfg_path = task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), task_name)
    try:
        import yaml

        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return bool(cfg.get("Articulation"))
    except Exception:
        return True


# Fix the run id for this entire eval invocation (across all in-process
# os.execv self-restarts and bash-level retries). When eval_policy.sh
# launches us it exports ROBODOJO_RUN_ID up-front; if a developer runs
# main.py directly we generate one here and propagate it via the
# environment so subsequent execv calls see the same value.
if not os.environ.get("ROBODOJO_RUN_ID"):
    os.environ["ROBODOJO_RUN_ID"] = make_run_id()
os.environ["ROBODOJO_RUN_ID"] = safe_path_component(os.environ["ROBODOJO_RUN_ID"], "ROBODOJO_RUN_ID")

enable_monitor = _physx_monitor_needed(args_cli.task_name)
print(f"[main] PhysX monitor enabled={enable_monitor} (task={args_cli.task_name})")
if enable_monitor or args_cli.service_session:
    # Start before AppLauncher so Kit inherits the redirected stdout/stderr fds.
    from src.eval_client.physx_warning_monitor import (
        PhysXBrokenError,
        PhysXFatalError,
        get_monitor,
    )

    get_monitor().start(enabled=True)

# Camera frames must not lag physics: make each Kit update wait for its frame.
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args_cli)

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from omegaconf import OmegaConf

from env.global_configs import ENV_CONFIG_PATH
from src.eval_client.eval_env import create_eval_env
from src.vlm_rubric.result_store import ResultStoreError, load_simulator_manifest
from utils.cluttered_generator import UnStableError
from utils.load_file import load_yaml
from utils.pipeline_utils import process_config, process_randomization, resolve_random_task_num_envs

BENCHMARK_PATH = os.path.join(ROOT_DIR, "task", BENCHMARK)


def _eval_batch_from_deploy(policy_name):
    deploy_yml_path = os.path.join(ROOT_DIR, "XPolicyLab", "policy", policy_name, "deploy.yml")
    deploy_yml = load_yaml(deploy_yml_path) if os.path.isfile(deploy_yml_path) else {}
    return bool(deploy_yml.get("eval_batch", False))


def _resume_manifest_path(eval_cfg, run_id):
    """Mirror of EvalEnv.resume_manifest_path() so we can load BEFORE
    constructing the env. Keeping the layout aligned avoids drift between
    the writer and reader paths.
    """
    safe_task_name = safe_path_component(eval_cfg["task_name"], "task_name")
    safe_policy_name = safe_path_component(eval_cfg["policy_name"], "policy_name")
    safe_config_name = safe_path_component(eval_cfg["config_name"], "config_name")
    safe_additional_info = safe_path_component(eval_cfg.get("additional_info", ""), "additional_info", allow_empty=True)
    safe_run_id = safe_path_component(run_id, "ROBODOJO_RUN_ID")
    eval_seed_component = safe_path_component(f"{eval_cfg.get('seed', 0)}_{safe_additional_info}", "eval seed")
    return os.path.join(
        os.environ.get("ROBODOJO_OUTPUT_ROOT", "eval_result"),
        BENCHMARK,
        safe_task_name,
        safe_policy_name,
        safe_config_name,
        eval_seed_component,
        f"_resume_{safe_run_id}.json",
    )


def _load_resume_manifest(eval_cfg, run_id):
    """Return parsed manifest dict, or None if no resume is in progress."""
    path = _resume_manifest_path(eval_cfg, run_id)
    data = load_simulator_manifest(Path(path))
    if data is None:
        return None
    print(
        f"[main] resuming from manifest {path} "
        f"(success={data.get('success_nums')} fail={data.get('fail_nums')} "
        f"unstable={data.get('unstable_nums', 0)} "
        f"completed={len(data.get('completed_layout_ids') or [])} "
        f"abandoned={len(data.get('abandoned_layout_ids') or [])} "
        f"unstable_layouts={len(data.get('unstable_layout_ids') or [])} "
        f"restart_count={data.get('restart_count', 0)})"
    )
    return data


def _delete_resume_manifest(env):
    """Best-effort cleanup at normal completion. Failure is non-fatal."""
    try:
        path = env.resume_manifest_path()
    except Exception:
        return
    try:
        if os.path.exists(path):
            os.unlink(path)
            print(f"[main] removed resume manifest {path} (eval completed)")
    except Exception as e:
        print(f"[main] failed to unlink resume manifest {path}: {e}")


def _close_model_client(env):
    """Best-effort graceful close for policy communication."""
    try:
        model_client = getattr(env, "model_client", None)
        close = getattr(model_client, "close", None)
        if callable(close):
            close()
    except Exception as e:
        print(f"[main] failed to close model client: {e}")


def _restart_or_exit(env, *recovery_args):
    """Compatibility wrapper around the simulator-independent recovery helper.

    The current entry point passes ``(env, fatal_msg)``.  The former private
    helper accepted a now-unused ``simulation_app`` between those arguments,
    so accepting both forms keeps integrations that call it directly working
    while ensuring fatal recovery never closes Kit first.
    """

    if len(recovery_args) == 1:
        fatal_msg = recovery_args[0]
    elif len(recovery_args) == 2:
        _, fatal_msg = recovery_args
    else:
        raise TypeError("_restart_or_exit() expects env and fatal message")
    restart_or_exit(env, fatal_msg, max_restarts=MAX_INPROC_RESTARTS)


FATAL_INFRA_EXCEPTIONS = (
    ImportError,
    ConnectionError,
    TimeoutError,
    FileNotFoundError,
    PermissionError,
    OSError,
)


def _is_fatal_infra_error(exc: Exception) -> bool:
    if isinstance(exc, FATAL_INFRA_EXCEPTIONS):
        return True
    return any(
        cls.__module__.startswith("websockets") and cls.__name__ == "WebSocketException" for cls in type(exc).__mro__
    )


def _close_failed_evaluation(env):
    _close_model_client(env)
    try:
        env.close()
    except Exception:
        pass
    if enable_monitor:
        get_monitor().shutdown()


def _exit_for_shell_restart(env, fatal_msg):
    """Compatibility wrapper that leaves shell-level recovery to the script."""

    exit_for_shell_restart(env, fatal_msg)


def main(env=None, resident=False, owner=None, *, action_type=None):
    """Assemble the env config, build the eval env, and run the eval loop with
    PhysX crash/resume recovery until the requested episode count is reached.
    """
    if resident:
        from utils.service_session import EnvironmentOwner, completed_progress
        if env is not None:
            raise ValueError("Resident jobs cannot reuse an environment")
        if owner is None:
            owner = EnvironmentOwner(simulation_app)
    task_name = args_cli.task_name
    enable_monitor = _physx_monitor_needed(task_name)
    num_envs = args_cli.num_envs
    eval_cfg_name = args_cli.env_cfg_type
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, eval_cfg_name + ".yml"))
    if num_envs is None:
        num_envs = int(load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml"))["scene"]["num_envs"])
    eval_cfg["task_name"] = task_name
    eval_cfg["num_envs"] = num_envs
    eval_cfg["device_id"] = args_cli.device_id
    eval_batch = _eval_batch_from_deploy(args_cli.policy_name)
    eval_cfg["eval_batch"] = eval_batch
    eval_cfg["policy_name"] = args_cli.policy_name
    eval_cfg["additional_info"] = args_cli.additional_info
    eval_cfg["seed"] = args_cli.seed
    eval_cfg["physx_monitor_enabled"] = enable_monitor

    deploy_cfg = {}
    deploy_cfg["policy_name"] = args_cli.policy_name
    deploy_cfg["port"] = args_cli.port
    deploy_cfg["host"] = args_cli.host
    deploy_cfg["protocol"] = args_cli.protocol
    deploy_cfg["policy_server_url"] = args_cli.policy_server_url or f"ws://{args_cli.host}:{args_cli.port}"
    deploy_cfg["evaluation_id"] = os.environ["ROBODOJO_RUN_ID"]
    deploy_cfg["trial_id"] = f"{task_name}-{os.environ['ROBODOJO_RUN_ID']}"
    deploy_cfg["action_case_id"] = f"{task_name}_case"
    deploy_cfg["repeat_index"] = None
    if action_type is not None:
        deploy_cfg["action_type"] = action_type
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "scene",
                    eval_cfg["config"]["scene"] + ".yml",
                )
            ),
            "camera": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "camera",
                    eval_cfg["config"]["camera"] + ".yml",
                )
            ),
            "robot": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "robot",
                    eval_cfg["config"]["robot"] + ".yml",
                )
            ),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), task_name)),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
    )
    capped_num_envs = resolve_random_task_num_envs(task_name, num_envs, env_cfg.sim)
    if capped_num_envs != num_envs:
        print(f"[main] Random task {task_name}: num_envs capped {num_envs} -> {capped_num_envs} ")
    num_envs = capped_num_envs
    if not eval_batch and num_envs != 1:
        print(
            f"[main] eval_batch=false in XPolicyLab/policy/{args_cli.policy_name}/deploy.yml; "
            f"forcing num_envs {num_envs} -> 1"
        )
        num_envs = 1
    eval_cfg["num_envs"] = num_envs
    OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)

    explicit_layout_ids = None
    if resident:
        try:
            explicit_layout_ids = json.loads(os.environ["ROBODOJO_LAYOUT_IDS"])
        except (KeyError, json.JSONDecodeError) as exc:
            raise ValueError("Resident shard layout IDs are missing or invalid") from exc
        if (
            not isinstance(explicit_layout_ids, list)
            or not explicit_layout_ids
            or any(type(value) is not int or value < 0 for value in explicit_layout_ids)
            or explicit_layout_ids != sorted(explicit_layout_ids)
            or len(set(explicit_layout_ids)) != len(explicit_layout_ids)
        ):
            raise ValueError("Resident shard layout IDs must be sorted and unique")

    if os.environ.get("EVAL_NUM"):
        _env_eval_num = os.environ.get("EVAL_NUM")
        if str(_env_eval_num).lower() != "native":
            eval_num = min(int(_env_eval_num), int(eval_num))
    if explicit_layout_ids is not None:
        if eval_num != len(explicit_layout_ids):
            raise ValueError("Resident shard layouts exceed the task native eval limit")
        eval_cfg["layout_ids"] = explicit_layout_ids
        OmegaConf.update(
            env_cfg,
            "eval_cfg.layout_ids",
            explicit_layout_ids,
            force_add=True,
        )
    eval_cfg["eval_num"] = eval_num
    OmegaConf.update(env_cfg, "eval_cfg.eval_num", eval_num, force_add=True)

    # Resolve task/native and EVAL_NUM limits before constructing any vector
    # scene, robot, camera or per-environment seed arrays.
    allocated_num_envs = effective_num_envs(num_envs, eval_num)
    if allocated_num_envs != num_envs:
        print(f"[main] Effective eval_num={eval_num}: num_envs capped {num_envs} -> {allocated_num_envs}")
    num_envs = allocated_num_envs
    eval_cfg["num_envs"] = num_envs
    OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)

    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )

    env_cfg.sim.seed = [0 for _ in range(num_envs)]
    PROFILE.metadata.update({
        "num_envs": num_envs, "eval_num": eval_num, "task": task_name,
        "sim_config": OmegaConf.to_container(env_cfg.sim, resolve=True),
    })
    run_id = os.environ["ROBODOJO_RUN_ID"]
    resume_state = None if resident else _load_resume_manifest(eval_cfg, run_id)
    if env is None:
        env = create_eval_env(env_cfg, simulation_app, resume_state=resume_state)
        if resident:
            owner.adopt(env)
    else:
        env.configure_evaluation(env_cfg)
    eval_time = env.success_nums + env.fail_nums
    if eval_time >= eval_num:
        # Already complete on resume - nothing left to do.
        env.env_seeds = None
    else:
        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
    while env.env_seeds is not None:
        retry_round = False
        if enable_monitor:
            get_monitor().reset()
        bad_envs = None
        try:
            PROFILE.set_phase("reset")
            env.reset(seed=env.env_seeds)
            if resident:
                PROFILE.metadata.setdefault("resets", []).append({
                    "layout_ids": list(env.env_seeds),
                    "layout_files": [env.seed_manager.seed_info[s]["scene_layout"] for s in env.env_seeds],
                    "action_queues_empty": all(q.is_empty() for q in env.robot_manager.control_manager.control_queue),
                    "render_products": len(env.capture_manager.tiled_render_products),
                    "renderer_history_reset": env._renderer_history_reset,
                    "details_before_episode": len(env.eval_result["details"]),
                    "video_writers_before_episode": len(env.video_writers),
                    "take_action_count": list(env.take_action_cnt),
                })
            PROFILE.set_phase("episode")
            env.run_eval()
            PROFILE.set_phase("finalize")
            env.seed_manager.eval_step()

        except PhysXFatalError as e:
            if resident:
                raise
            # Unrecoverable: GPU/CUDA context is dead. Persist progress
            # and re-exec (or sys.exit(99) for bash to restart).
            if not enable_monitor:
                raise
            if get_monitor().requires_shell_restart():
                _exit_for_shell_restart(env, str(e))
            _restart_or_exit(env, str(e))

        except PhysXBrokenError as e:
            if resident:
                raise
            # Monitor caught the warning in time. Abandon broken-env seeds and
            # refill from the queue rather than counting simulator errors as
            # policy failures.
            active_env_slots = set(getattr(env, "current_env_seed_map", {}).keys())
            active_bad = sorted(i for i in e.broken_envs if i in active_env_slots)
            if active_bad:
                bad_envs = active_bad
            else:
                bad_envs = None
                env.seed_manager.eval_step()

        except UnStableError:
            if resident:
                raise
            env.seed_manager.eval_step()
        except ResultStoreError:
            # The service owner retains interrupted artifacts and retires its environment.
            if resident:
                raise
            _close_failed_evaluation(env)
            raise
        except Exception as e:
            if resident:
                raise
            import traceback

            print(
                f"[Eval] unhandled exception during reset/run_eval: {type(e).__name__}: {e}",
                flush=True,
            )
            traceback.print_exc()
            if enable_monitor and get_monitor().is_fatal():
                fatal_msg = get_monitor().get_fatal_message() or str(e)
                if get_monitor().requires_shell_restart():
                    _exit_for_shell_restart(env, fatal_msg)
                _restart_or_exit(env, fatal_msg)
            active_env_slots = set(getattr(env, "current_env_seed_map", {}).keys())
            bad = {i for i in get_monitor().get_broken_envs() if i in active_env_slots} if enable_monitor else set()
            if bad:
                print(
                    f"[PhysX] downstream exception {type(e).__name__} with "
                    f"monitor broken_envs={sorted(bad)}; treating as PhysX break."
                )
                bad_envs = sorted(bad)
            elif _is_fatal_infra_error(e):
                print(
                    f"[Eval] fatal infrastructure error ({type(e).__name__}); aborting evaluation.",
                    flush=True,
                )
                _close_failed_evaluation(env)
                raise
            else:
                try:
                    env.record_batch_failure(e)
                except ResultStoreError:
                    _close_failed_evaluation(env)
                    raise
                env.seed_manager.eval_step()

        if bad_envs is not None:
            # Abandon broken-env seeds, refill from the seed queue, and
            # retry this round iff there is at least one real seed left.
            bad_seeds = env.get_seeds_for_envs(bad_envs)
            env.abandoned_seeds.update(bad_seeds)
            try:
                env.persist_resume_manifest()
            except Exception as persist_error:
                print(f"[PhysX] persist_resume_manifest after abandon failed: {persist_error}", flush=True)

            replacements = env.seed_manager.get_seeds(max_count=len(bad_envs)) or []
            bad_env_set = set(bad_envs)
            active_bad = bad_env_set & set(env.current_env_seed_map)
            already_unstable_seeds = set(getattr(env, "unstable_seeds", ()))
            new_batch = [None] * env.num_envs
            for env_idx, seed in env.current_env_seed_map.items():
                if env_idx not in bad_env_set and seed not in already_unstable_seeds:
                    new_batch[env_idx] = seed
            for k, env_idx in enumerate(bad_envs):
                if k < len(replacements):
                    new_batch[env_idx] = replacements[k]
            env.env_seeds = new_batch

            real_remaining = sum(1 for s in env.env_seeds if s is not None)
            print(
                f"[PhysX] broken envs={bad_envs} -> abandon seeds={sorted(bad_seeds)}; "
                f"refill from queue={replacements}; new batch={env.env_seeds}; "
                f"real_remaining={real_remaining}"
            )
            env.close()
            if real_remaining == 0 or not active_bad:
                print("[PhysX] no actionable seeds remaining in this batch, advancing.")
                retry_round = False
            else:
                retry_round = True

        if retry_round:
            continue

        print(f"Success nums: {env.success_nums}, Fail nums: {env.fail_nums}, Unstable nums: {env.unstable_nums}")
        eval_time = env.success_nums + env.fail_nums
        if eval_time >= eval_num:
            break

        if resident:
            progress = completed_progress(env)
            PROFILE.set_phase("environment_teardown")
            refs = owner.detach()
            env = None
            owner.collect(refs)
            PROFILE.set_phase("configuration")
            env = create_eval_env(env_cfg, simulation_app, resume_state=progress)
            owner.adopt(env)
        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
        if env.env_seeds is None:
            print("No more seeds to run, exiting.")
            break

        if not resident:
            env.close()

    _close_model_client(env)
    if resident:
        env.model_client = None
        if env.success_nums + env.fail_nums != eval_num:
            raise RuntimeError("Resident evaluation did not complete its denominator")
        return env
    env.close()
    if env.success_nums + env.fail_nums >= eval_num:
        _delete_resume_manifest(env)
    if enable_monitor:
        get_monitor().shutdown()
    close_profiled_app(simulation_app)


if __name__ == "__main__":
    if args_cli.service_session:
        from utils.service_session import serve

        serve(args_cli, main, simulation_app, PROFILE)
    else:
        main()
