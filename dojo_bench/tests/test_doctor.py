"""Tests for `dojo-bench fetch-assets`, `doctor`, and `dummy_policy_server`."""
import json
import socket
import tarfile
import threading
import pytest

from dojo_bench.doctor import fetch_assets, run_doctor
from dojo_bench.manifest import load_manifest


def test_fetch_assets_and_schedule_verification(tmp_path):
    manifest = load_manifest()
    src_root = tmp_path / "stage"
    for suite in ("verb_switch", "contact_primitives"):
        for row in manifest["suites"][suite]:
            fp = src_root / "schedules" / row["schedule"]
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(json.dumps({"key": row["key"]}), encoding="utf-8")

    tar_p = tmp_path / "core_schedules.tar.gz"
    with tarfile.open(tar_p, "w:gz") as tf:
        tf.add(src_root / "schedules", arcname="schedules")

    dest = tmp_path / "unpacked"
    res = fetch_assets(str(tar_p), dest)
    assert res["ok"] is True
    assert res["schedules_found"] == 220
    assert res["schedules_expected"] == 220

    ok, rep = run_doctor(schedules_dir=dest / "schedules")
    assert ok is True
    assert rep["checks"]["schedules"]["found"] == 220


def test_doctor_live_dummy_policy_server():
    websockets = pytest.importorskip("websockets.sync.server")
    pytest.importorskip("msgpack")
    pytest.importorskip("numpy")

    from dojo_bench.examples.dummy_policy_server import HoldPosePolicy, make_handler

    # Pick an ephemeral free port
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    policy = HoldPosePolicy(replan_steps=12)
    srv = websockets.serve(make_handler(policy), "127.0.0.1", port, max_size=32 << 20)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ok, rep = run_doctor(policy_url=f"ws://127.0.0.1:{port}")
        assert ok is True, rep
        ws_chk = rep["checks"]["policy_ws"]
        assert ws_chk["detected_protocol"] == "xpolicylab"
        assert ws_chk["detected_replan_steps"] == 12
        assert ws_chk["returned_chunk_len"] == 12
        assert ws_chk["max_quat_norm_err"] < 1e-5
    finally:
        srv.shutdown()
        t.join(timeout=5)
