# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private per-body publication custody, not whole-response disposal authority.

Context copies and queued native work retain the actual emitter. The observer
does not. Opaque callback/codec transfers stay unknown and cannot be cleared by
delivery, a global flush, task completion, or a caller-provided assertion.
"""

from contextlib import contextmanager
from contextvars import ContextVar

from nemo_relay._native import (
    _PublicationCustody,
    _PublicationEmitter,
    _create_publication_custody,
    _sync_thread_publication_emitter,
    _owned_llm_response,
    _scope_register_owned_llm_execution_intercept,
)

_emitter: ContextVar[_PublicationEmitter | None] = ContextVar("relay_publication_emitter", default=None)


def _sync_publication_emitter() -> None:
    """Synchronize a weak native fallback before context-sensitive APIs."""
    _sync_thread_publication_emitter(_emitter.get())


@contextmanager
def owned_publications():
    """Own one graph through scope exit, including failures and cancellation.

    The host retains the yielded native observer against its actual BODY/task.
    Drain it after exiting this context. Concurrent copied contexts keep the
    emitter alive. Nested ownership is refused rather than hiding outer roots.
    Legacy callers that never enter this context retain their existing behavior.
    """
    if _emitter.get() is not None:
        raise RuntimeError("nested publication custody is not supported")
    # Clear only a prior Python task's weak fallback, never an explicit native
    # binding. Native creation rejects any installed publication buffer/lineage
    # that could otherwise steal this graph's permits or unknown markers.
    _sync_publication_emitter()
    observer, emitter = _create_publication_custody()
    token = _emitter.set(emitter)
    try:
        _sync_publication_emitter()
        yield observer
    finally:
        _emitter.reset(token)
        _sync_publication_emitter()
        observer.seal()
        del emitter


async def wait_retired(observer: _PublicationCustody) -> None:
    """Wait outside the producing context; cancellation does not retire roots.

    Success covers this native publication graph only. Other response aliases
    and the host's output/cache/native-ACK gates remain independently required.
    An opaque transfer raises after tracked roots retire, leaving debt charged.
    """
    if _emitter.get() is not None:
        raise RuntimeError("publication retirement cannot wait inside a producing context")
    if type(observer) is not _PublicationCustody:
        raise TypeError("actual native publication observer required")
    await observer.wait_retired()


def owned_llm_response(observer: _PublicationCustody, value):
    """Retain the actual response in a native holder until conversion/drop.

    Only source-owned callbacks use this path. It does not account aliases
    saved elsewhere by a provider/consumer or grant any output-budget refund.
    """
    _sync_publication_emitter()
    return _owned_llm_response(observer, value)


def register_owned_llm_execution(handle, name, priority, callback, observer):
    """Register an exact callback required to return its native payload holder.

    Ordinary callbacks preserve their official chain behavior and remain
    opaque. Names and successful callback completion are never ownership proof.
    """
    from nemo_relay._context import ensure_scope_stack
    ensure_scope_stack()
    _scope_register_owned_llm_execution_intercept(handle.uuid, name, priority, callback, observer)
