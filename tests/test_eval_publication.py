"""CPU coverage for the service result, video and telemetry commit boundary."""

import json
import os
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
from test_service_session import load_method

from src.eval_client.video_workspace import encoder_workspace
from src.vlm_rubric import result_store
from utils.episode_telemetry import EpisodeTelemetry
from utils.result_lock import PENDING_VIDEO_DIR
from utils.save_file import format_video_saved_message


@pytest.fixture
def evaluation(tmp_path):
    namespace = {
        "os": os,
        "Path": Path,
        "ResultStoreError": result_store.ResultStoreError,
        "encoder_workspace": encoder_workspace,
        "format_video_saved_message": format_video_saved_message,
        "profiled": lambda name: lambda fn: fn,
        "save_simulator_result": result_store.save_simulator_result,
    }
    telemetry = EpisodeTelemetry(.004)
    telemetry.append(0, {}, {}, {}, {"head": 0})
    manifest = tmp_path / "_resume.json"
    env = SimpleNamespace(
        save_dir=str(tmp_path), _video_workspace=None, _stream_dir=None, video_writers={},
        eval_result={"details": {}}, success_nums=0, fail_nums=0, total_score=0.,
        unstable_nums=0, episode_nums=2, unstable_envs={1}, unstable_seeds=set(),
        current_env_seed_map={0: 7, 1: 11}, telemetry={0: telemetry}, telemetry_actions={},
        task_name="stack_bowls", config_name="arx_x5", eval_seed=0,
        resume_manifest_path=lambda: str(manifest),
    )
    env.get_seeds_for_envs = lambda slots: {env.current_env_seed_map[i] for i in slots}
    env.persist_resume_manifest = lambda *, batch_unstable: manifest.write_text(json.dumps({
        "unstable_layout_ids": sorted(env.get_seeds_for_envs(batch_unstable)),
    }))
    for method in (
        "_commit_batch", "_finalize_episode_videos", "_encoder_directory",
        "_abort_video_writers", "_release_encoder_directory", "save_video",
    ):
        function = load_method("src/eval_client/eval_env.py", "EvalEnv", method, namespace)
        setattr(env, method, MethodType(function, env))
    scratch = env._encoder_directory()
    out = scratch / "env0_head.tmp.mp4"
    out.write_bytes(b"fixture frames")
    writer = SimpleNamespace(
        out_path=out, n_frames=1, fps=25, width=32, height=24,
        request_close=lambda: None, close=lambda **kw: None, abort=lambda: out.unlink(missing_ok=True),
    )
    env.video_writers[0] = {"head": writer}
    return env


@pytest.mark.parametrize("interrupt", [False, True])
def test_batch_publishes_video_and_telemetry_with_the_result(evaluation, tmp_path, monkeypatch, interrupt):
    env = evaluation
    monkeypatch.setenv("SIM_SERVICE_PARENT_JOB_ID", "job")
    monkeypatch.setenv("SIM_SERVICE_SHARD_ID", "shard-001")
    result = tmp_path / "_result.json"
    video = tmp_path / "episode_0000000_head_success.mp4"
    sidecar = tmp_path / "episode_0000000.telemetry.json"
    records = [{"layout_id": 7, "success": True, "score": 1.0}]
    if interrupt:
        def refuse_commit(path, *args, **kwargs):
            assert path == result
            assert video.is_file() and sidecar.is_file()
            raise OSError("interrupted before result rename")
        monkeypatch.setattr(result_store, "atomic_write_json", refuse_commit)
        with pytest.raises(result_store.ResultStoreError, match="interrupted before result rename"):
            env._commit_batch(records, [(0, 0, "success")])
        assert not any(path.exists() for path in (result, video, sidecar))
        assert env.eval_result["details"] == {}
    else:
        env._commit_batch(records, [(0, 0, "success")])
        details = result_store.resume_simulator_details(result, {})
        assert details == {"0": {
            "layout_id": 7, "success": True, "score": 1.0, "parent_job_id": "job", "shard_id": "shard-001",
        }}
        assert (env.success_nums, env.fail_nums, env.unstable_nums) == (1, 0, 1)
        assert env.unstable_seeds == {11}
        assert video.read_bytes() == b"fixture frames"
        payload = json.loads(sidecar.read_text())
        assert payload["identity"]["layout_id"] == 7
        assert payload["videos"] == [{"path": video.name, "fps": 25, "frames": [0]}]
    assert json.loads(Path(env.resume_manifest_path()).read_text())["unstable_layout_ids"] == [11]
    assert not (tmp_path / PENDING_VIDEO_DIR).exists()
    assert env.video_writers == {} and env.telemetry == {}
    assert env._video_workspace is None


def test_standalone_recording_keeps_caller_path_and_metadata(evaluation, tmp_path):
    base = tmp_path / "adapter" / "videos" / "episode.mp4"
    videos = evaluation.save_video(0, str(base), "native_terminal")
    video = base.with_name("episode_head_native_terminal.mp4")
    assert video.read_bytes() == b"fixture frames"
    assert videos == {"head": {"path": video.name, "fps": 25}}
    assert evaluation._video_workspace is None
