"""Tests for the shared node cache quota and claim/reservation lifecycle.

Covers, against the stated requirements:

* capacity given in sample count at round creation; over-capacity rounds and
  regroups are refused (regroup failure keeps the old group/progress);
* quota-enabled fetches require generation + claim id, reserve the *actual*
  returned sample count (short/empty trailing batches reserve fewer/zero);
* one claim id is bound to exactly one batch; active claims only re-fetch
  their own batch, released ids can never reserve again;
* the earliest unfinished step's unconfirmed/unreserved batches get priority;
  other batches cannot reserve until those fit; insufficient space -> 503,
  retryable, nothing reserved;
* concurrent fetches never oversubscribe;
* release by claim id is idempotent; confirm and regroup never release;
  after regroup old ids can only return quota;
* every rule survives a service restart.
"""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "sampler.db"))
    with TestClient(app) as c:
        yield c


def make_round(client, samples, batch_size, ranks, round_id="r1", cache_capacity=None):
    body = {
        "round_id": round_id,
        "samples": samples,
        "batch_size": batch_size,
        "ranks": ranks,
    }
    if cache_capacity is not None:
        body["cache_capacity"] = cache_capacity
    resp = client.post("/rounds", json=body)
    assert resp.status_code == 201, resp.text
    return resp.json()


def claim(client, round_id, step, rank, claim_id, generation=0):
    return client.post(
        f"/rounds/{round_id}/steps/{step}/fetch",
        json={"rank": rank, "generation": generation, "claim_id": claim_id},
    )


def must_claim(client, round_id, step, rank, claim_id, generation=0):
    resp = claim(client, round_id, step, rank, claim_id, generation)
    assert resp.status_code == 200, resp.text
    return resp.json()


def release(client, round_id, claim_id):
    return client.post(f"/rounds/{round_id}/claims/{claim_id}/release")


def confirm_all(client, round_id, step, ranks, generation):
    for r in ranks:
        resp = client.post(
            f"/rounds/{round_id}/steps/{step}/confirm",
            json={"rank": r, "generation": generation},
        )
        assert resp.status_code == 200, resp.text


# --------------------------------------------------------------------------- #
# creation-time capacity validation
# --------------------------------------------------------------------------- #

def test_create_refused_when_a_step_cannot_fit_capacity(client):
    # step_size = 2 ranks * 4 = 8 samples per full step; cap 7 is unusable.
    resp = client.post(
        "/rounds",
        json={
            "samples": list(range(16)),
            "batch_size": 4,
            "ranks": ["a", "b"],
            "cache_capacity": 7,
        },
    )
    assert resp.status_code == 400
    # nothing was created
    assert client.get("/rounds/r1").status_code == 404


def test_create_accepts_capacity_holding_the_largest_step(client):
    state = make_round(
        client, list(range(10)), 3, ["a", "b"], round_id="fit", cache_capacity=6
    )
    assert state["cache_capacity"] == 6
    assert state["cache_quota_enabled"] is True
    info = client.get("/rounds/fit").json()
    assert info["cache_used"] == 0
    assert info["cache_available"] == 6
    assert info["active_claims"] == 0


def test_quota_disabled_round_keeps_plain_fetch(client):
    make_round(client, list(range(6)), 2, ["a"], round_id="plain")
    # no generation / claim_id needed when the quota is off
    resp = client.post("/rounds/plain/steps/0/fetch", json={"rank": "a"})
    assert resp.status_code == 200
    assert "claim_id" not in resp.json()
    state = client.get("/rounds/plain").json()
    assert state["cache_quota_enabled"] is False
    assert "cache_used" not in state


# --------------------------------------------------------------------------- #
# claim id lifecycle
# --------------------------------------------------------------------------- #

def test_claim_requires_generation_and_claim_id(client):
    make_round(client, list(range(8)), 2, ["a"], round_id="q", cache_capacity=4)
    resp = client.post("/rounds/q/steps/0/fetch", json={"rank": "a"})
    assert resp.status_code == 400
    resp = client.post(
        "/rounds/q/steps/0/fetch",
        json={"rank": "a", "generation": 0},
    )
    assert resp.status_code == 400


def test_same_claim_id_refetches_identical_batch_and_reuses_reservation(client):
    make_round(client, list(range(8)), 2, ["a", "b"], round_id="q", cache_capacity=4)
    first = must_claim(client, "q", 0, "a", "c-a0")
    assert first["samples"] == [0, 1]
    assert first["reserved"] == 2
    assert first["reused_claim"] is False
    assert first["cache_used"] == 2

    second = must_claim(client, "q", 0, "a", "c-a0")
    assert second["samples"] == first["samples"]
    assert second["reused_claim"] is True
    # re-fetching does not reserve twice
    assert second["cache_used"] == 2
    assert client.get("/rounds/q").json()["active_claims"] == 1


def test_claim_id_bound_to_one_batch_cannot_be_used_for_another(client):
    make_round(client, list(range(8)), 2, ["a", "b"], round_id="q", cache_capacity=8)
    must_claim(client, "q", 0, "a", "c-a0")
    # same id, other step
    resp = claim(client, "q", 1, "a", "c-a0")
    assert resp.status_code == 409
    # same id, other rank
    resp = claim(client, "q", 0, "b", "c-a0")
    assert resp.status_code == 409


def test_batch_can_only_be_claimed_once_by_a_different_id(client):
    make_round(client, list(range(8)), 2, ["a", "b"], round_id="q", cache_capacity=8)
    must_claim(client, "q", 0, "a", "c-a0")
    resp = claim(client, "q", 0, "a", "c-other")
    assert resp.status_code == 409
    # the original claim id still works
    assert must_claim(client, "q", 0, "a", "c-a0")["samples"] == [0, 1]


def test_released_claim_id_can_never_reserve_again(client):
    make_round(client, list(range(8)), 2, ["a"], round_id="q", cache_capacity=4)
    must_claim(client, "q", 0, "a", "c0")
    rel = release(client, "q", "c0")
    assert rel.status_code == 200
    body = rel.json()
    assert body["released"] is True
    assert body["returned_slots"] == 2
    assert body["cache_used"] == 0

    # the same id cannot claim anything anymore
    resp = claim(client, "q", 0, "a", "c0")
    assert resp.status_code == 409
    # a fresh id can take the now-free batch
    fresh = must_claim(client, "q", 0, "a", "c1")
    assert fresh["samples"] == [0, 1]
    assert fresh["cache_used"] == 2


def test_release_is_idempotent_including_unknown_ids(client):
    make_round(client, list(range(8)), 2, ["a"], round_id="q", cache_capacity=4)
    must_claim(client, "q", 0, "a", "c0")

    first = release(client, "q", "c0").json()
    second = release(client, "q", "c0").json()
    unknown = release(client, "q", "ghost").json()
    assert first["released"] is True and first["duplicate"] is False
    assert second["released"] is False and second["duplicate"] is True
    assert second["returned_slots"] == 0
    assert unknown["duplicate"] is True


# --------------------------------------------------------------------------- #
# actual returned sample count (short / empty batches)
# --------------------------------------------------------------------------- #

def test_short_and_empty_batches_reserve_actual_count(client):
    # 7 samples, batch 3, two ranks: step 1 -> rank a gets [6] (1), b gets []
    # Capacity must hold a full step (6); the trailing step reserves only 1.
    make_round(client, list(range(7)), 3, ["a", "b"], round_id="q", cache_capacity=7)
    short = must_claim(client, "q", 1, "a", "c-short")
    empty = must_claim(client, "q", 1, "b", "c-empty")
    assert short["samples"] == [6]
    assert short["reserved"] == 1
    assert empty["samples"] == []
    assert empty["reserved"] == 0
    assert client.get("/rounds/q").json()["cache_used"] == 1


# --------------------------------------------------------------------------- #
# priority of the earliest unfinished step
# --------------------------------------------------------------------------- #

def test_prefetch_blocked_until_earliest_step_batches_fit(client):
    # step_size 4 (2 ranks x 2), cap 4: exactly one full step fits.
    make_round(client, list(range(12)), 2, ["a", "b"], round_id="q", cache_capacity=4)
    must_claim(client, "q", 0, "a", "c-a0")  # 2 slots
    must_claim(client, "q", 0, "b", "c-b0")  # 2 slots -> full

    # a later step cannot reserve while the cache is full
    resp = claim(client, "q", 1, "a", "c-a1")
    assert resp.status_code == 503
    body = resp.json()
    assert body["retryable"] is True
    assert body["requested"] == 2
    assert body["earliest_unfinished_step"] == 0
    assert body["cache_used"] == 4  # nothing was reserved
    assert client.get("/rounds/q").json()["active_claims"] == 2

    # re-fetching an existing claim is always allowed (takes no new space)
    assert must_claim(client, "q", 0, "a", "c-a0")["samples"] == [0, 1]

    # evict one earliest-step batch: the freed 2 slots must remain available
    # for that unreserved batch, so the later step cannot consume them
    release(client, "q", "c-a0")  # used 2, free 2, priority need back to 2
    resp = claim(client, "q", 1, "a", "c-a1")
    assert resp.status_code == 503
    assert resp.json()["priority_need"] == 2
    assert resp.json()["cache_used"] == 2

    # re-cover the earliest step: priority need drops to zero, but the cache
    # is full again, so the later step still waits for a release
    must_claim(client, "q", 0, "a", "c-a0b")  # used 4 again
    assert claim(client, "q", 1, "a", "c-a1").status_code == 503
    release(client, "q", "c-b0")              # loader evicts b: used 2
    # b's batch is now unreserved: its 2 slots are reserved for it, so a
    # later step still cannot squeeze in
    resp = claim(client, "q", 1, "a", "c-a1")
    assert resp.status_code == 503
    must_claim(client, "q", 0, "b", "c-b0b")  # earliest step fully covered, used 4

    # the earliest step completes; once the loader evicts it, the next step can
    # finally grow into the freed space without any priority constraint
    confirm_all(client, "q", 0, ["a", "b"], 0)
    release(client, "q", "c-a0b")
    release(client, "q", "c-b0b")
    nxt = must_claim(client, "q", 1, "a", "c-a1")
    assert nxt["samples"] == [4, 5]
    assert nxt["cache_used"] == 2


def test_prefetch_allowed_while_room_for_priority_remains(client):
    # Larger cap (8) demonstrates the "leave enough room" side of the rule:
    # a later batch is admitted as long as the free space left after admission
    # still covers the earliest step's pending batches.
    make_round(client, list(range(12)), 2, ["a", "b"], round_id="q", cache_capacity=8)
    must_claim(client, "q", 0, "b", "c-b0")  # rank a never claims: need stays 2
    # used 2, later batch of 2 admitted: free left = 4 >= priority need 2
    ok = must_claim(client, "q", 1, "a", "c-a1")
    assert ok["cache_used"] == 4
    # another later batch of 2 would leave only 2 free — still exactly the
    # priority need, so it is admitted (boundary: used 4 + need 2 + size 2 == 8)
    more = must_claim(client, "q", 1, "b", "c-b1")
    assert more["cache_used"] == 6
    # a third later batch would leave 0 free while 2 slots are still owed to
    # the earliest step's rank-a batch
    resp = claim(client, "q", 2, "a", "c-a2")
    assert resp.status_code == 503
    assert resp.json()["priority_need"] == 2
    assert resp.json()["cache_available"] == 2
    # covering the earliest step's missing batch frees it from the priority
    # set; with used 6, one more batch fits (need is now 0)
    must_claim(client, "q", 0, "a", "c-a0")  # used 8, earliest step fully covered
    assert claim(client, "q", 2, "a", "c-a2").status_code == 503  # cache full
    release(client, "q", "c-b1")             # free 2
    assert must_claim(client, "q", 2, "a", "c-a2")["cache_used"] == 8


def test_confirming_does_not_release_slots(client):
    make_round(client, list(range(8)), 2, ["a", "b"], round_id="q", cache_capacity=4)
    must_claim(client, "q", 0, "a", "c-a0")
    must_claim(client, "q", 0, "b", "c-b0")
    confirm_all(client, "q", 0, ["a", "b"], 0)
    # progress advanced but the reservations still hold every slot
    state = client.get("/rounds/q").json()
    assert state["completed_steps"] == 1
    assert state["cache_used"] == 4
    resp = claim(client, "q", 1, "a", "c-a1")
    assert resp.status_code == 503
    # explicit release frees space and the next step proceeds
    release(client, "q", "c-a0")
    release(client, "q", "c-b0")
    nxt = must_claim(client, "q", 1, "a", "c-a1")
    assert nxt["samples"] == [4, 5]


def test_partially_confirmed_earliest_step_keeps_priority(client):
    # step_size 4, cap 6.
    make_round(client, list(range(12)), 2, ["a", "b"], round_id="q", cache_capacity=6)
    must_claim(client, "q", 0, "a", "c-a0")  # 2
    # b never claims: its batch stays unconfirmed AND unreserved (need 2)
    resp = client.post(
        "/rounds/q/steps/0/confirm",
        json={"rank": "a", "generation": 0},
    )
    assert resp.status_code == 200
    assert client.get("/rounds/q").json()["completed_steps"] == 0

    # a later batch of 2 fits: used 2 + own 2 + b's priority 2 == cap 6
    ok = must_claim(client, "q", 1, "a", "c-a1")
    assert ok["cache_used"] == 4
    # a second later batch of 2 would eat the 2 slots kept for b
    resp = claim(client, "q", 1, "b", "c-b1")
    assert resp.status_code == 503
    assert resp.json()["priority_need"] == 2  # b of the earliest step pending
    assert resp.json()["cache_available"] == 2

    # once b claims its priority batch, the earliest step's own need is gone,
    # but the high-water mark advances only after b confirms as well
    got_b = must_claim(client, "q", 0, "b", "c-b0")
    assert got_b["samples"] == [2, 3]
    assert client.get("/rounds/q").json()["cache_used"] == 6
    # the cache is full; later batches must wait for explicit releases
    resp = claim(client, "q", 2, "a", "c-a2")
    assert resp.status_code == 503

    # confirming the whole step does not free anything; releasing does.
    # After completion the high-water mark moves to step 1, whose unreserved
    # batches now form the priority set.
    client.post(
        "/rounds/q/steps/0/confirm",
        json={"rank": "b", "generation": 0},
    )
    assert client.get("/rounds/q").json()["completed_steps"] == 1
    release(client, "q", "c-b0")  # free 2; step 1's pending batches keep priority
    resp = claim(client, "q", 2, "a", "c-a2")
    assert resp.status_code == 503
    assert resp.json()["earliest_unfinished_step"] == 1
    release(client, "q", "c-a0")  # free another 2; enough room for step 1 now
    nxt = must_claim(client, "q", 2, "a", "c-a2")
    assert nxt["samples"] == [8, 9]


# --------------------------------------------------------------------------- #
# regroup interaction
# --------------------------------------------------------------------------- #

def test_regroup_does_not_release_old_claims_and_old_ids_only_release(client):
    make_round(client, list(range(20)), 2, ["a", "b"], round_id="q", cache_capacity=8)
    must_claim(client, "q", 0, "a", "old-a0")  # 2
    must_claim(client, "q", 0, "b", "old-b0")  # 2
    confirm_all(client, "q", 0, ["a", "b"], 0)

    state = client.put(
        "/rounds/q/group", json={"ranks": ["x", "y"], "batch_size": 2}
    ).json()
    assert state["generation"] == 1
    # old reservations still count against the shared quota
    assert client.get("/rounds/q").json()["cache_used"] == 4

    # old-generation ids cannot fetch with the new generation
    resp = claim(client, "q", 0, "x", "old-a0", generation=1)
    assert resp.status_code == 409
    # they can still return their quota
    rel = release(client, "q", "old-a0")
    assert rel.json()["returned_slots"] == 2
    assert client.get("/rounds/q").json()["cache_used"] == 2
    release(client, "q", "old-b0")

    nxt = must_claim(client, "q", 0, "x", "new-x0", generation=1)
    assert nxt["samples"] == [4, 5]  # base_offset = 4 after step 0


def test_regroup_refused_when_new_step_does_not_fit_and_state_kept(client):
    make_round(client, list(range(40)), 2, ["a", "b"], round_id="q", cache_capacity=4)
    confirm_all(client, "q", 0, ["a", "b"], 0)  # 4 consumed
    # new group: 3 ranks x batch 2 = step_size 6 > capacity 4
    resp = client.put(
        "/rounds/q/group", json={"ranks": ["x", "y", "z"], "batch_size": 2}
    )
    assert resp.status_code == 409
    state = client.get("/rounds/q").json()
    assert state["generation"] == 0
    assert state["ranks"] == ["a", "b"]
    assert state["completed_steps"] == 1
    # old group still served normally
    assert must_claim(client, "q", 1, "a", "c-a1")["samples"] == [4, 5]


def test_regroup_capacity_check_uses_actual_last_step_size(client):
    # 10 samples; after 4 consumed, 6 remain: the new generation's single step
    # only covers 6 samples even though step_size is also 6 — it fits cap 6.
    make_round(client, list(range(10)), 2, ["a", "b"], round_id="q", cache_capacity=6)
    confirm_all(client, "q", 0, ["a", "b"], 0)
    resp = client.put(
        "/rounds/q/group", json={"ranks": ["x", "y", "z"], "batch_size": 2}
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["total_steps"] == 1
    got = must_claim(client, "q", 0, "x", "c-x0", generation=1)
    assert got["samples"] == [4, 5]


# --------------------------------------------------------------------------- #
# concurrency
# --------------------------------------------------------------------------- #

def test_fetch_racing_regroup_never_attaches_claim_to_old_generation(
    tmp_path, monkeypatch
):
    """A fetch that passes pre-checks must still observe a regroup that commits
    first, because every quota-mode check is repeated inside the transaction."""
    db_file = str(tmp_path / "sampler.db")
    monkeypatch.setenv("DB_PATH", db_file)

    with TestClient(app) as c:
        make_round(c, list(range(20)), 2, ["a", "b"], round_id="q", cache_capacity=8)
        confirm_all(c, "q", 0, ["a", "b"], 0)

        outcomes = []

        def do_fetch() -> None:
            with TestClient(app) as local:
                r = local.post(
                    "/rounds/q/steps/1/fetch",
                    json={"rank": "a", "generation": 0, "claim_id": "race-1"},
                )
                outcomes.append(("fetch", r.status_code))

        def do_regroup() -> None:
            with TestClient(app) as local:
                r = local.put("/rounds/q/group", json={"ranks": ["x", "y"]})
                outcomes.append(("regroup", r.status_code))

        t1 = threading.Thread(target=do_fetch)
        t2 = threading.Thread(target=do_regroup)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert ("regroup", 201) in outcomes
        state = c.get("/rounds/q").json()
        assert state["generation"] == 1
        # Either the fetch won the race (active claim bound to gen 0, which is
        # now only releasable), or it lost and got 409 — never a gen-1 claim
        # silently created from a generation-0 request.
        if ("fetch", 200) in outcomes:
            assert state["active_claims"] == 1
            row = c.post(
                "/rounds/q/steps/1/fetch",
                json={"rank": "x", "generation": 1, "claim_id": "race-1"},
            )
            assert row.status_code == 409  # id bound to the old generation
            rel = c.post("/rounds/q/claims/race-1/release")
            assert rel.json()["generation"] == 0
        else:
            assert ("fetch", 409) in outcomes
            assert state["active_claims"] == 0
        # the new generation can always make progress with a fresh claim
        ok = c.post(
            "/rounds/q/steps/0/fetch",
            json={"rank": "x", "generation": 1, "claim_id": "fresh-1"},
        )
        assert ok.status_code == 200
        assert ok.json()["samples"] == [4, 5]


def test_concurrent_claims_never_oversubscribe(tmp_path, monkeypatch):
    db_file = str(tmp_path / "sampler.db")
    monkeypatch.setenv("DB_PATH", db_file)

    with TestClient(app) as setup:
        # 30 samples, batch 1, 10 ranks => step_size 10, capacity 10.
        body = {
            "round_id": "race",
            "samples": list(range(30)),
            "batch_size": 1,
            "ranks": [f"r{i}" for i in range(10)],
            "cache_capacity": 10,
        }
        assert setup.post("/rounds", json=body).status_code == 201

    results: list[tuple[int, int]] = []  # (status, reserved)
    lock = threading.Lock()

    def worker(worker_id: int) -> None:
        # each thread gets its own client/connection over the same database
        with TestClient(app) as local:
            for step in range(3):
                for rank in range(10):
                    cid = f"w{worker_id}-s{step}-r{rank}"
                    resp = local.post(
                        f"/rounds/race/steps/{step}/fetch",
                        json={
                            "rank": f"r{rank}",
                            "generation": 0,
                            "claim_id": cid,
                        },
                    )
                    with lock:
                        results.append((resp.status_code, resp.json().get("reserved", 0)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    ok = [r for r in results if r[0] == 200]
    busy = [r for r in results if r[0] == 503]
    clash = [r for r in results if r[0] == 409]
    # every accepted reservation added one slot; the ten slots must never be
    # exceeded regardless of how the contending requests interleaved
    assert sum(r[1] for r in ok) == 10
    assert len(ok) == 10
    assert busy, "contention must have produced retryable 503 responses"
    assert clash, "contention on the same batch must produce 409 responses"
    assert all(r[0] in (200, 503, 409) for r in results)

    with TestClient(app) as check:
        info = check.get("/rounds/race").json()
        assert info["cache_used"] == 10
        assert info["cache_available"] == 0
        assert info["active_claims"] == 10


# --------------------------------------------------------------------------- #
# restart persistence of the reservation rules
# --------------------------------------------------------------------------- #

def test_restart_preserves_claims_and_released_state(tmp_path, monkeypatch):
    db_file = str(tmp_path / "sampler.db")
    monkeypatch.setenv("DB_PATH", db_file)

    with TestClient(app) as c1:
        make_round(c1, list(range(8)), 2, ["a", "b"], round_id="q", cache_capacity=4)
        must_claim(c1, "q", 0, "a", "c-a0")
        must_claim(c1, "q", 0, "b", "c-b0")
        release(c1, "q", "c-b0")
        # exhausted while c-b0 was held: this must have been a 503 earlier;
        # after release the slot accounting must still be exact post-restart

    with TestClient(app) as c2:
        info = c2.get("/rounds/q").json()
        assert info["cache_used"] == 2
        assert info["cache_available"] == 2
        assert info["active_claims"] == 1
        # active claim still returns the same batch
        same = must_claim(c2, "q", 0, "a", "c-a0")
        assert same["samples"] == [0, 1]
        # released id stays dead
        assert claim(c2, "q", 0, "b", "c-b0").status_code == 409
        # freeing the old active claim lets a new id reserve the batch
        release(c2, "q", "c-a0")
        fresh = must_claim(c2, "q", 0, "b", "c-b1")
        assert fresh["samples"] == [2, 3]
        assert c2.get("/rounds/q").json()["cache_used"] == 2


def test_restart_keeps_regroup_generation_and_old_claims_releasable(
    tmp_path, monkeypatch
):
    db_file = str(tmp_path / "sampler.db")
    monkeypatch.setenv("DB_PATH", db_file)

    with TestClient(app) as c1:
        make_round(c1, list(range(16)), 2, ["a", "b"], round_id="q", cache_capacity=8)
        must_claim(c1, "q", 0, "a", "old-a0")
        must_claim(c1, "q", 0, "b", "old-b0")
        confirm_all(c1, "q", 0, ["a", "b"], 0)
        assert c1.put(
            "/rounds/q/group", json={"ranks": ["x", "y"]}
        ).status_code == 201

    with TestClient(app) as c2:
        state = c2.get("/rounds/q").json()
        assert state["generation"] == 1
        assert state["cache_used"] == 4  # old reservations survived
        # stale generation fetch rejected
        assert claim(c2, "q", 0, "x", "old-a0", generation=1).status_code == 409
        # old ids still releasable, after which the new generation can claim
        assert release(c2, "q", "old-a0").json()["returned_slots"] == 2
        assert release(c2, "q", "old-b0").json()["returned_slots"] == 2
        nxt = must_claim(c2, "q", 0, "x", "new-x0", generation=1)
        assert nxt["samples"] == [4, 5]
