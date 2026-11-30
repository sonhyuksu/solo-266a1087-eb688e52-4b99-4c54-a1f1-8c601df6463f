"""Distributed data-loader sampling API.

One *round* of training is an ordered, duplicate-free list of sample ids plus a
per-rank batch size and an ordered rank list (the *group*). Ranks fetch batches
step by step; within a step the samples are sliced in rank-list order so no two
ranks ever receive the same sample. Confirmations may arrive out of order, but
the committed progress only advances across steps that are contiguously
confirmed by the whole group. Submitting a new rank list starts a new
*generation* that re-slices from the last completed position in O(1); batches
and confirmations of superseded generations are void.

A round may additionally declare a shared node cache quota
(``cache_capacity`` measured in sample slots). All ranks on the node draw from
the same quota. When quota control is enabled, every fetch must carry the
current ``generation`` and a client-chosen *claim id*:

* a claim id is permanently bound to one batch (generation/step/rank);
* while its reservation is active the same claim id can only re-fetch that very
  batch and always gets the identical samples;
* a batch already reserved by another claim id cannot be reserved again;
* a released claim id can never reserve space again — it can only be used to
  return quota (releasing it again is a no-op);
* reservations hold the *actual* number of samples returned, so short and
  empty trailing batches reserve fewer / zero slots;
* before any other batch may take new space, enough free slots must remain for
  every not-yet-confirmed and not-yet-reserved batch of the earliest
  unfinished step; if the request would not fit, it occupies nothing and the
  client may retry;
* the loader releases a reservation by claim id once the batch is moved out of
  the cache; confirming a step or regrouping never releases reservations;
* after a regroup, claim ids of old generations can only be released; their
  reservations keep counting against the quota until explicitly returned.

All mutating paths run in ``BEGIN IMMEDIATE`` transactions, so concurrent
fetches can never oversubscribe the quota. Every state change is persisted,
which means the same rules hold after a restart.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from fastapi import Depends, FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from . import db


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def canon(value: Any) -> str:
    """Canonical JSON encoding; distinguishes 1 from "1"."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> Iterator[sqlite3.Connection]:
    conn = db.connect()
    try:
        yield conn
    finally:
        conn.close()


def load_round(conn: sqlite3.Connection, round_id: str) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM rounds WHERE round_id = ?", (round_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"round {round_id!r} not found")
    return row


def current_generation(conn: sqlite3.Connection, round_id: str) -> sqlite3.Row:
    return conn.execute(
        "SELECT * FROM generations WHERE round_id = ? ORDER BY seq DESC LIMIT 1",
        (round_id,),
    ).fetchone()


def total_steps_of(gen: sqlite3.Row, total_samples: int) -> int:
    remaining = total_samples - gen["base_offset"]
    if remaining <= 0:
        return 0
    return -(-remaining // gen["step_size"])  # ceil division


def rank_index(ranks: list[Any], rank: Any) -> int | None:
    key = canon(rank)
    for i, r in enumerate(ranks):
        if canon(r) == key:
            return i
    return None


def ensure_unique(values: list[Any], what: str) -> None:
    seen: set[str] = set()
    for v in values:
        key = canon(v)
        if key in seen:
            raise HTTPException(status_code=400, detail=f"duplicate {what}: {v!r}")
        seen.add(key)


def batch_size_at(
    gen: sqlite3.Row, total_samples: int, step: int, rank_idx: int
) -> int:
    """Actual sample count of one rank's batch (last steps may be short/empty)."""
    start = gen["base_offset"] + step * gen["step_size"] + rank_idx * gen["batch_size"]
    if start >= total_samples:
        return 0
    end = min(start + gen["batch_size"], total_samples)
    return end - start


def step_sample_count(gen: sqlite3.Row, total_samples: int, step: int) -> int:
    """Actual number of samples covered by a whole step."""
    start = gen["base_offset"] + step * gen["step_size"]
    if start >= total_samples:
        return 0
    return min(gen["step_size"], total_samples - start)


def largest_step_sample_count(
    gen: sqlite3.Row, total_samples: int
) -> int:
    """Largest step of a generation; every full step covers step_size samples."""
    total_steps = total_steps_of(gen, total_samples)
    if total_steps == 0:
        return 0
    return max(step_sample_count(gen, total_samples, s) for s in range(total_steps))


def active_reserved(conn: sqlite3.Connection, round_id: str) -> int:
    """Sample slots currently held by active reservations of any generation."""
    row = conn.execute(
        "SELECT COALESCE(SUM(size), 0) AS used FROM claims"
        " WHERE round_id = ? AND status = 'active'",
        (round_id,),
    ).fetchone()
    return row["used"]


def priority_need(
    conn: sqlite3.Connection,
    round_id: str,
    gen: sqlite3.Row,
    total_samples: int,
    ranks: list[Any],
) -> int:
    """Slots still needed by unconfirmed, unreserved batches of the earliest
    unfinished step. These batches must be guaranteed space before any other
    batch may reserve new slots."""
    total_steps = total_steps_of(gen, total_samples)
    if gen["completed_steps"] >= total_steps:
        return 0
    step = gen["completed_steps"]  # earliest unfinished step
    need = 0
    for idx, rank in enumerate(ranks):
        confirmed = conn.execute(
            "SELECT 1 FROM confirmations"
            " WHERE round_id = ? AND gen_seq = ? AND step = ? AND rank_json = ?",
            (round_id, gen["seq"], step, canon(rank)),
        ).fetchone()
        if confirmed is not None:
            continue
        reserved = conn.execute(
            "SELECT 1 FROM claims"
            " WHERE round_id = ? AND gen_seq = ? AND step = ? AND rank_json = ?"
            " AND status = 'active'",
            (round_id, gen["seq"], step, canon(rank)),
        ).fetchone()
        if reserved is not None:
            continue
        need += batch_size_at(gen, total_samples, step, idx)
    return need


def load_batch_samples(
    conn: sqlite3.Connection,
    round_id: str,
    gen: sqlite3.Row,
    total_samples: int,
    step: int,
    rank_idx: int,
) -> list[Any]:
    start = gen["base_offset"] + step * gen["step_size"] + rank_idx * gen["batch_size"]
    end = min(start + gen["batch_size"], total_samples)
    if start >= total_samples:
        return []
    rows = conn.execute(
        "SELECT sample_json FROM samples"
        " WHERE round_id = ? AND idx >= ? AND idx < ? ORDER BY idx",
        (round_id, start, end),
    ).fetchall()
    return [json.loads(r["sample_json"]) for r in rows]


def generation_state(round_row: sqlite3.Row, gen: sqlite3.Row) -> dict[str, Any]:
    total_samples = round_row["total_samples"]
    total_steps = total_steps_of(gen, total_samples)
    completed = gen["completed_steps"]
    consumed = min(gen["base_offset"] + completed * gen["step_size"], total_samples)
    return {
        "round_id": round_row["round_id"],
        "generation": gen["seq"],
        "ranks": json.loads(gen["ranks_json"]),
        "batch_size": gen["batch_size"],
        "step_size": gen["step_size"],
        "base_offset": gen["base_offset"],
        "total_samples": total_samples,
        "total_steps": total_steps,
        "completed_steps": completed,
        "last_completed_step": completed - 1 if completed > 0 else None,
        "consumed_samples": consumed,
        "remaining_samples": total_samples - consumed,
        "completed": completed >= total_steps,
        "cache_capacity": round_row["cache_capacity"],
        "cache_quota_enabled": round_row["cache_capacity"] is not None,
    }


# --------------------------------------------------------------------------- #
# request models
# --------------------------------------------------------------------------- #

class CreateRoundRequest(BaseModel):
    round_id: str | None = None
    samples: list[Any] = Field(min_length=1)
    batch_size: int = Field(ge=1)
    ranks: list[Any] = Field(min_length=1)
    # Shared node-wide cache quota in sample count. Omitted => quota control
    # disabled and fetches keep the plain deterministic behaviour.
    cache_capacity: int | None = Field(default=None, ge=1)


class FetchRequest(BaseModel):
    rank: Any
    # Required only when the round has cache quota control enabled.
    generation: int | None = None
    claim_id: str | None = Field(default=None, min_length=1)


class ConfirmRequest(BaseModel):
    rank: Any
    generation: int  # echo of the generation returned by fetch; stale ones are void


class ChangeGroupRequest(BaseModel):
    ranks: list[Any] = Field(min_length=1)
    batch_size: int | None = Field(default=None, ge=1)


class ReleaseRequest(BaseModel):
    claim_id: str


# --------------------------------------------------------------------------- #
# application
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="sampler", version="1.0.0", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict[str, bool]:
    return {"ok": True}


@app.post("/rounds", status_code=201)
def create_round(
    req: CreateRoundRequest, conn: sqlite3.Connection = Depends(get_conn)
) -> dict[str, Any]:
    """Register a training round: ordered unique sample ids, per-rank batch
    size and the initial rank list (generation 0).

    An optional ``cache_capacity`` caps the sample slots shared by all ranks.
    The request is rejected when even one step of the round cannot fit the
    cap, otherwise no step could ever make progress under the priority rule.
    """
    ensure_unique(req.samples, "sample id")
    ensure_unique(req.ranks, "rank")
    round_id = req.round_id or uuid.uuid4().hex
    step_size = req.batch_size * len(req.ranks)
    ts = utcnow()

    conn.execute("BEGIN IMMEDIATE")
    try:
        # Validate against the would-be generation without materialising it.
        stub = {"base_offset": 0, "step_size": step_size,
                "batch_size": req.batch_size}
        if req.cache_capacity is not None and largest_step_sample_count(
            stub, len(req.samples)
        ) > req.cache_capacity:
            conn.execute("ROLLBACK")
            raise HTTPException(
                400,
                f"cache_capacity {req.cache_capacity} is smaller than the"
                f" largest step ({largest_step_sample_count(stub, len(req.samples))}"
                " samples); no step could fit, refusing to create the round",
            )
        conn.execute(
            "INSERT INTO rounds (round_id, batch_size, total_samples,"
            " cache_capacity, created_at) VALUES (?, ?, ?, ?, ?)",
            (round_id, req.batch_size, len(req.samples), req.cache_capacity, ts),
        )
        conn.execute(
            "INSERT INTO generations (round_id, seq, base_offset, batch_size,"
            " ranks_json, step_size, completed_steps, created_at)"
            " VALUES (?, 0, 0, ?, ?, ?, 0, ?)",
            (round_id, req.batch_size, json.dumps(req.ranks, ensure_ascii=False),
             step_size, ts),
        )
        conn.executemany(
            "INSERT INTO samples (round_id, idx, sample_json) VALUES (?, ?, ?)",
            [(round_id, i, canon(s)) for i, s in enumerate(req.samples)],
        )
        conn.execute("COMMIT")
    except HTTPException:
        raise
    except sqlite3.IntegrityError:
        conn.execute("ROLLBACK")
        if conn.execute(
            "SELECT 1 FROM rounds WHERE round_id = ?", (round_id,)
        ).fetchone():
            raise HTTPException(409, f"round {round_id!r} already exists")
        raise HTTPException(400, "duplicate sample id")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return generation_state(load_round(conn, round_id), current_generation(conn, round_id))


@app.get("/rounds/{round_id}")
def get_round(
    round_id: str, conn: sqlite3.Connection = Depends(get_conn)
) -> dict[str, Any]:
    """Progress of the round: current generation, last completed step, etc."""
    round_row = load_round(conn, round_id)
    state = generation_state(round_row, current_generation(conn, round_id))
    if round_row["cache_capacity"] is not None:
        state["cache_used"] = active_reserved(conn, round_id)
        state["cache_available"] = round_row["cache_capacity"] - state["cache_used"]
        state["active_claims"] = conn.execute(
            "SELECT COUNT(*) AS c FROM claims"
            " WHERE round_id = ? AND status = 'active'",
            (round_id,),
        ).fetchone()["c"]
    return state


@app.post("/rounds/{round_id}/steps/{step}/fetch")
def fetch_batch(
    round_id: str,
    step: int,
    req: FetchRequest,
    response: Response,
    conn: sqlite3.Connection = Depends(get_conn),
) -> dict[str, Any]:
    """Fetch the batch of ``rank`` at ``step``.

    Without cache quota control this is a deterministic read: re-fetching
    within the same group returns the identical batch (also after a restart),
    and any not-yet-completed step can be prefetched.

    With quota control the request must carry the current ``generation`` and a
    ``claim_id``. Re-fetching with the same claim id returns its bound batch;
    new reservations are admitted only when enough free slots remain for the
    earliest unfinished step's still-pending batches. When there is not enough
    space the call reserves nothing and returns HTTP 503 so the caller can
    retry after releasing something.
    """
    round_row = load_round(conn, round_id)
    total_samples = round_row["total_samples"]
    gen0 = current_generation(conn, round_id)
    total_steps0 = total_steps_of(gen0, total_samples)
    if step < 0 or step >= total_steps0:
        raise HTTPException(
            404, f"step {step} out of range [0, {total_steps0}) for generation {gen0['seq']}"
        )
    ranks0 = json.loads(gen0["ranks_json"])
    idx0 = rank_index(ranks0, req.rank)
    if idx0 is None:
        raise HTTPException(403, f"rank {req.rank!r} is not in the current group")

    # ---- plain deterministic mode (no shared cache quota) ---------------- #
    if round_row["cache_capacity"] is None:
        samples = load_batch_samples(conn, round_id, gen0, total_samples, step, idx0)
        return {
            "round_id": round_id,
            "generation": gen0["seq"],
            "step": step,
            "rank": req.rank,
            "rank_index": idx0,
            "batch_size": gen0["batch_size"],
            "samples": samples,
            "is_last_step": step == total_steps0 - 1,
            "total_steps": total_steps0,
            "completed_steps": gen0["completed_steps"],
        }

    # ---- quota-controlled mode ------------------------------------------- #
    if req.generation is None or req.claim_id is None:
        raise HTTPException(
            400,
            "cache quota is enabled for this round; fetch requires"
            " 'generation' and 'claim_id' in the request body",
        )

    conn.execute("BEGIN IMMEDIATE")
    try:
        # Re-read inside the serialised transaction: a regroup may have
        # committed after the request entered the endpoint, so a reservation
        # can never be attached to a superseded generation.
        gen = current_generation(conn, round_id)
        if req.generation != gen["seq"]:
            conn.execute("ROLLBACK")
            raise HTTPException(
                409,
                f"stale generation {req.generation}; current generation is {gen['seq']};"
                " old claim ids can only be released",
            )
        total_steps = total_steps_of(gen, total_samples)
        if step < 0 or step >= total_steps:
            conn.execute("ROLLBACK")
            raise HTTPException(
                404,
                f"step {step} out of range [0, {total_steps}) for generation {gen['seq']}",
            )
        ranks = json.loads(gen["ranks_json"])
        idx = rank_index(ranks, req.rank)
        if idx is None:
            conn.execute("ROLLBACK")
            raise HTTPException(403, f"rank {req.rank!r} is not in the current group")
        size = batch_size_at(gen, total_samples, step, idx)
        rank_key = canon(req.rank)

        claim = conn.execute(
            "SELECT * FROM claims WHERE round_id = ? AND claim_id = ?",
            (round_id, req.claim_id),
        ).fetchone()

        if claim is not None:
            if claim["status"] == "released":
                conn.execute("ROLLBACK")
                raise HTTPException(
                    409,
                    f"claim_id {req.claim_id!r} has already been released and can"
                    " never reserve space again",
                )
            # An active claim id is permanently bound to one batch.
            if (claim["gen_seq"], claim["step"], claim["rank_json"]) != (
                gen["seq"], step, rank_key
            ):
                conn.execute("ROLLBACK")
                raise HTTPException(
                    409,
                    f"claim_id {req.claim_id!r} is already bound to generation"
                    f" {claim['gen_seq']} step {claim['step']} rank"
                    f" {claim['rank_json']}; re-fetch that batch with the same"
                    " claim id or use a new claim id",
                )
            samples = load_batch_samples(
                conn, round_id, gen, total_samples, step, idx
            )
            used = active_reserved(conn, round_id)
            conn.execute("COMMIT")
            return _fetch_response(
                round_row, gen, total_steps, step, req.rank, idx, samples,
                req.claim_id, size, used, reused=True,
            )

        # New claim id: this batch must not already be reserved by another one.
        existing = conn.execute(
            "SELECT claim_id FROM claims"
            " WHERE round_id = ? AND gen_seq = ? AND step = ? AND rank_json = ?"
            " AND status = 'active'",
            (round_id, gen["seq"], step, rank_key),
        ).fetchone()
        if existing is not None:
            conn.execute("ROLLBACK")
            raise HTTPException(
                409,
                f"the batch (generation {gen['seq']}, step {step}, rank"
                f" {req.rank!r}) is already reserved by claim_id"
                f" {existing['claim_id']!r}; re-fetch it with that claim id",
            )

        used = active_reserved(conn, round_id)
        # Space that must be kept for not-yet-confirmed, not-yet-reserved
        # batches of the earliest unfinished step.
        need = priority_need(conn, round_id, gen, total_samples, ranks)
        capacity = round_row["cache_capacity"]
        if step == gen["completed_steps"]:
            # This request is itself one of the priority batches, so it is
            # already counted in ``need``; just make sure the whole priority
            # set fits.
            admitted = used + need <= capacity
        else:
            # Other batches may only take space *after* room is left for every
            # pending batch of the earliest unfinished step.
            admitted = used + need + size <= capacity
        if not admitted:
            conn.execute("ROLLBACK")
            response.status_code = 503
            response.headers["Retry-After"] = "1"
            return {
                "error": "cache_quota_exhausted",
                "retryable": True,
                "round_id": round_id,
                "generation": gen["seq"],
                "step": step,
                "rank": req.rank,
                "claim_id": req.claim_id,
                "cache_capacity": capacity,
                "cache_used": used,
                "cache_available": capacity - used,
                "requested": size,
                "earliest_unfinished_step": gen["completed_steps"],
                "priority_need": need,
                "detail": (
                    "not enough free sample slots while reserving space for the"
                    " earliest unfinished step; release completed/evicted"
                    " batches and retry; no slots were reserved"
                ),
            }

        try:
            conn.execute(
                "INSERT INTO claims (round_id, claim_id, gen_seq, step, rank_json,"
                " size, status, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, 'active', ?)",
                (round_id, req.claim_id, gen["seq"], step, rank_key, size, utcnow()),
            )
        except sqlite3.IntegrityError:
            # A concurrent request inserted the same claim id first.
            conn.execute("ROLLBACK")
            raise HTTPException(
                409, f"claim_id {req.claim_id!r} was taken by a concurrent request"
            )
        samples = load_batch_samples(conn, round_id, gen, total_samples, step, idx)
        used_after = used + size
        conn.execute("COMMIT")
    except HTTPException:
        raise
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return _fetch_response(
        round_row, gen, total_steps, step, req.rank, idx, samples,
        req.claim_id, size, used_after, reused=False,
    )


def _fetch_response(
    round_row: sqlite3.Row,
    gen: sqlite3.Row,
    total_steps: int,
    step: int,
    rank: Any,
    idx: int,
    samples: list[Any],
    claim_id: str,
    reserved: int,
    used: int,
    reused: bool,
) -> dict[str, Any]:
    capacity = round_row["cache_capacity"]
    return {
        "round_id": round_row["round_id"],
        "generation": gen["seq"],
        "step": step,
        "rank": rank,
        "rank_index": idx,
        "batch_size": gen["batch_size"],
        "samples": samples,
        "is_last_step": step == total_steps - 1,
        "total_steps": total_steps,
        "completed_steps": gen["completed_steps"],
        "claim_id": claim_id,
        "reserved": reserved,
        "reused_claim": reused,
        "cache_capacity": capacity,
        "cache_used": used,
        "cache_available": capacity - used,
    }


@app.post("/rounds/{round_id}/steps/{step}/confirm")
def confirm_step(
    round_id: str,
    step: int,
    req: ConfirmRequest,
    conn: sqlite3.Connection = Depends(get_conn),
) -> dict[str, Any]:
    """Confirm that ``rank`` finished ``step`` of ``generation``.

    Confirmations are idempotent and may arrive out of order; committed
    progress only advances across contiguously fully-confirmed steps.
    Confirmations carrying a superseded generation are void and not counted.
    Confirming never releases a cache reservation — only an explicit release
    does.
    """
    round_row = load_round(conn, round_id)
    conn.execute("BEGIN IMMEDIATE")
    try:
        gen = current_generation(conn, round_id)
        if req.generation != gen["seq"]:
            conn.execute("ROLLBACK")
            return {
                "counted": False,
                "reason": "stale_generation",
                "round_id": round_id,
                "generation": req.generation,
                "current_generation": gen["seq"],
                "step": step,
            }
        total_steps = total_steps_of(gen, round_row["total_samples"])
        if step < 0 or step >= total_steps:
            conn.execute("ROLLBACK")
            raise HTTPException(404, f"step {step} out of range [0, {total_steps})")
        ranks = json.loads(gen["ranks_json"])
        if rank_index(ranks, req.rank) is None:
            conn.execute("ROLLBACK")
            raise HTTPException(403, f"rank {req.rank!r} is not in the current group")

        cur = conn.execute(
            "INSERT OR IGNORE INTO confirmations"
            " (round_id, gen_seq, step, rank_json, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (round_id, gen["seq"], step, canon(req.rank), utcnow()),
        )
        duplicate = cur.rowcount == 0

        # Advance the high-water mark over contiguously fully-confirmed steps.
        group_size = len(ranks)
        completed = gen["completed_steps"]
        while completed < total_steps:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM confirmations"
                " WHERE round_id = ? AND gen_seq = ? AND step = ?",
                (round_id, gen["seq"], completed),
            ).fetchone()
            if row["c"] < group_size:
                break
            completed += 1
        if completed != gen["completed_steps"]:
            conn.execute(
                "UPDATE generations SET completed_steps = ?"
                " WHERE round_id = ? AND seq = ?",
                (completed, round_id, gen["seq"]),
            )
        conn.execute("COMMIT")
    except HTTPException:
        raise
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return {
        "counted": True,
        "duplicate": duplicate,
        "round_id": round_id,
        "generation": gen["seq"],
        "step": step,
        "completed_steps": completed,
        "last_completed_step": completed - 1 if completed > 0 else None,
        "round_completed": completed >= total_steps,
    }


@app.post("/rounds/{round_id}/claims/{claim_id}/release")
def release_claim(
    round_id: str,
    claim_id: str,
    conn: sqlite3.Connection = Depends(get_conn),
) -> dict[str, Any]:
    """Return the cache slots reserved by ``claim_id`` after the loader has
    moved that batch out of the node cache.

    Releasing is idempotent: unknown or already-released claim ids have no
    side effect. Claim ids from superseded generations are released normally;
    that is the only thing they can still do after a regroup.
    """
    round_row = load_round(conn, round_id)
    conn.execute("BEGIN IMMEDIATE")
    try:
        claim = conn.execute(
            "SELECT * FROM claims WHERE round_id = ? AND claim_id = ?",
            (round_id, claim_id),
        ).fetchone()
        if claim is None or claim["status"] == "released":
            conn.execute("ROLLBACK")
            return {
                "round_id": round_id,
                "claim_id": claim_id,
                "released": False,
                "duplicate": True,
                "returned_slots": 0,
            }
        returned = claim["size"]
        conn.execute(
            "UPDATE claims SET status = 'released', released_at = ?"
            " WHERE round_id = ? AND claim_id = ? AND status = 'active'",
            (utcnow(), round_id, claim_id),
        )
        used = active_reserved(conn, round_id)
        capacity = round_row["cache_capacity"]
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return {
        "round_id": round_id,
        "claim_id": claim_id,
        "released": True,
        "duplicate": False,
        "generation": claim["gen_seq"],
        "step": claim["step"],
        "returned_slots": returned,
        "cache_used": used,
        "cache_available": capacity - used if capacity is not None else None,
    }


@app.put("/rounds/{round_id}/group", status_code=201)
def change_group(
    round_id: str,
    req: ChangeGroupRequest,
    conn: sqlite3.Connection = Depends(get_conn),
) -> dict[str, Any]:
    """Register a new rank list (optionally a new per-rank batch size).

    The new generation re-slices from the last completed position. This is a
    single row insert — its cost does not grow with the number of remaining
    samples. Unfinished and prefetched batches of the old group are void, and
    its late confirmations are not counted. Existing reservations are *not*
    released: old claim ids keep occupying quota until explicitly released,
    and remain releasable. When cache quota is enabled, the regroup is
    rejected if any step of the new group would exceed the total capacity;
    the original group and its progress are then left untouched.
    """
    ensure_unique(req.ranks, "rank")
    round_row = load_round(conn, round_id)
    total_samples = round_row["total_samples"]

    conn.execute("BEGIN IMMEDIATE")
    try:
        gen = current_generation(conn, round_id)
        consumed = min(
            gen["base_offset"] + gen["completed_steps"] * gen["step_size"],
            total_samples,
        )
        if consumed >= total_samples:
            conn.execute("ROLLBACK")
            raise HTTPException(409, "round already completed; nothing left to redistribute")
        batch_size = req.batch_size if req.batch_size is not None else gen["batch_size"]
        step_size = batch_size * len(req.ranks)
        candidate = {
            "base_offset": consumed,
            "step_size": step_size,
            "batch_size": batch_size,
        }
        capacity = round_row["cache_capacity"]
        if capacity is not None:
            largest = largest_step_sample_count(candidate, total_samples)
            if largest > capacity:
                conn.execute("ROLLBACK")
                raise HTTPException(
                    409,
                    f"regroup refused: the new group's largest step covers"
                    f" {largest} samples but cache_capacity is only {capacity};"
                    " keeping the previous group and progress",
                )
        conn.execute(
            "INSERT INTO generations (round_id, seq, base_offset, batch_size,"
            " ranks_json, step_size, completed_steps, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
            (round_id, gen["seq"] + 1, consumed, batch_size,
             json.dumps(req.ranks, ensure_ascii=False),
             step_size, utcnow()),
        )
        conn.execute("COMMIT")
    except HTTPException:
        raise
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return generation_state(round_row, current_generation(conn, round_id))
