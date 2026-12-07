"""Cancellation must unwind model interventions before reporting completion."""
import threading
import time

import pytest

from neural_weight_lab.jobs import ResearchJobs


def finish(jobs, identifier, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = jobs.get(identifier)
        if result["status"] not in {"queued", "running"}:
            return result
        time.sleep(0.005)
    raise AssertionError("Job did not finish")


def test_queue_is_bounded_serial_and_cancel_unwinds():
    jobs = ResearchJobs(capacity=2)
    started, release = threading.Event(), threading.Event()
    restored, sequence = [], []

    def first(check):
        started.set()
        try:
            assert release.wait(3)
            check()
        finally:
            restored.append(True)

    try:
        one = jobs.submit("first", "session", 0, first)
        assert started.wait(2)
        two = jobs.submit("second", "session", 0, lambda check: sequence.append("ran"))
        with pytest.raises(ValueError, match="full"):
            jobs.submit("third", "session", 0, lambda check: {})
        assert jobs.get(two["id"])["status"] == "queued"
        assert jobs.cancel(one["id"])["cancel_requested"]
        jobs.cancel(two["id"])
        assert not restored  # Cancellation cannot kill a running operation.
        release.set()
        assert finish(jobs, one["id"])["status"] == "cancelled"
        assert restored == [True]
        assert finish(jobs, two["id"])["status"] == "cancelled"
        assert sequence == []
        assert not jobs.busy
    finally:
        release.set()
        jobs.close()


def test_failed_jobs_do_not_poison_worker_and_results_are_copied():
    jobs = ResearchJobs()
    try:
        def failing(check):
            raise ValueError("invalid example")
        failed = jobs.submit("bad", "session", 3, failing)
        result = finish(jobs, failed["id"])
        assert result["status"] == "failed" and "invalid example" in result["error"]
        good = jobs.submit("good", "session", 3, lambda check: {"values": [1]})
        result = finish(jobs, good["id"])
        result["result"]["values"].append(2)
        assert jobs.get(good["id"])["result"] == {"values": [1]}
        assert all("result" not in job for job in jobs.list())
        assert jobs.cancel(good["id"])["status"] == "succeeded"
    finally:
        jobs.close()


def test_late_cancel_does_not_hide_completed_commit():
    jobs = ResearchJobs()
    entered, release = threading.Event(), threading.Event()
    try:
        def committed(check):
            check()
            entered.set()
            assert release.wait(2)
            return {"experiment_id": "recorded"}
        job = jobs.submit("complete", "session", 0, committed)
        assert entered.wait(2)
        jobs.cancel(job["id"])
        release.set()
        result = finish(jobs, job["id"])
        assert result["status"] == "succeeded"
        assert result["result"]["experiment_id"] == "recorded"
    finally:
        release.set()
        jobs.close()


def test_shutdown_cancels_queued_work_and_retention_is_bounded():
    jobs = ResearchJobs(retained=2)
    identifiers = []
    for i in range(4):
        job = jobs.submit("done", "session", i, lambda check: {})
        identifiers.append(job["id"])
        assert finish(jobs, job["id"])["status"] == "succeeded"
    assert len(jobs.list()) == 2
    with pytest.raises(FileNotFoundError):
        jobs.get(identifiers[0])
    jobs.close()
    with pytest.raises(ValueError, match="shutting down"):
        jobs.submit("late", "session", 4, lambda check: {})
