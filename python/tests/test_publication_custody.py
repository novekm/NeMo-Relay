# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actual native ownership cases. Source authored here, not execution receipts."""

import asyncio
import contextvars
import threading

import pytest

from nemo_relay import scope, subscribers
from nemo_relay._publication import owned_publications, wait_retired


def test_restored_native_binding_refuses_new_owner_without_retiring_foreign_roots():
    from nemo_relay._native import capture_thread_scope_stack, restore_thread_scope_stack

    async def run():
        original = capture_thread_scope_stack()
        with owned_publications() as first:
            foreign = capture_thread_scope_stack()
        restore_thread_scope_stack(foreign)
        entered = []
        try:
            with pytest.raises(Exception, match="conflicts with an installed native publication context"):
                with owned_publications() as second:
                    entered.append(second)
                    scope.event("must-not-publish-under-the-wrong-owner")
            assert not entered
            pending = asyncio.create_task(wait_retired(first))
            await asyncio.sleep(0)
            assert not pending.done()  # Refusing B must not silently drop A.
        finally:
            restore_thread_scope_stack(original)
        del foreign
        await asyncio.wait_for(pending, 2)
    asyncio.run(run())


def test_restoring_a_foreign_binding_during_a_body_refuses_use_and_keeps_body_unknown():
    from nemo_relay._native import capture_thread_scope_stack, restore_thread_scope_stack

    async def run():
        original = capture_thread_scope_stack()
        with owned_publications() as first:
            foreign = capture_thread_scope_stack()
        with owned_publications() as second:
            restore_thread_scope_stack(foreign)
            try:
                with pytest.raises(Exception, match="emitter conflicts with an installed native publication context"):
                    scope.event("must-refuse-misattributed-use")
            finally:
                restore_thread_scope_stack(original)
        with pytest.raises(Exception, match="unaccounted transfers"):
            await asyncio.wait_for(wait_retired(second), 2)
        del foreign
        await asyncio.wait_for(wait_retired(first), 2)
    asyncio.run(run())


def test_owned_callback_cannot_substitute_a_plain_result_for_actual_payload_custody():
    import nemo_relay as relay
    from nemo_relay._publication import register_owned_llm_execution

    async def run():
        async def ordinary_result(name, request, context, next_call):
            return {"response": "not a retained native holder"}

        async def fallback(request):
            raise AssertionError("typed callback was not invoked")

        with owned_publications() as observer:
            with relay.scope.scope("typed-result-refusal", relay.ScopeType.Agent) as handle:
                register_owned_llm_execution(handle, "same-name-is-not-proof", 0, ordinary_result, observer)
                with pytest.raises(Exception, match="did not return its actual response holder"):
                    await relay.llm.execute("test", relay.LLMRequest({}, {}), fallback)
        with pytest.raises(Exception, match="unaccounted transfers"):
            await asyncio.wait_for(wait_retired(observer), 2)
    asyncio.run(run())


def test_explicit_foreign_binding_retains_its_captured_root_until_dropped():
    from nemo_relay._native import capture_thread_scope_stack
    from nemo_relay._publication import _sync_publication_emitter

    async def run():
        with owned_publications() as observer:
            binding = capture_thread_scope_stack()
        _sync_publication_emitter()  # No current emitter must not dispose binding.
        pending = asyncio.create_task(wait_retired(observer))
        await asyncio.sleep(0)
        assert not pending.done()
        del binding
        await asyncio.wait_for(pending, 2)
    asyncio.run(run())


def test_copied_context_survives_scope_exit_and_waiter_cancellation():
    async def run():
        with owned_publications() as observer:
            copied = contextvars.copy_context()
        first = asyncio.create_task(wait_retired(observer))
        await asyncio.sleep(0)
        assert not first.done()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(wait_retired(observer))
        await asyncio.sleep(0)
        assert not second.done()
        del copied
        await asyncio.wait_for(second, 2)
    asyncio.run(run())


def test_an_unrelated_live_producer_is_not_globally_flushed():
    async def run():
        with owned_publications() as first:
            copied = contextvars.copy_context()
        with owned_publications() as second:
            pass
        await asyncio.wait_for(wait_retired(second), 2)
        del copied
        await asyncio.wait_for(wait_retired(first), 2)
    asyncio.run(run())


def test_opaque_subscriber_is_delivered_but_never_a_disposal_receipt():
    started, release = threading.Event(), threading.Event()
    retained_events = []

    def retain(event):
        retained_events.append(event)
        started.set()
        assert release.wait(timeout=3)

    async def run():
        subscribers.register("custody-retained-copy", retain)
        try:
            with owned_publications() as observer:
                scope.event("owned-event", data={"response": "still retained"})
            assert await asyncio.to_thread(started.wait, 2)
            pending = asyncio.create_task(wait_retired(observer))
            await asyncio.sleep(0)
            assert not pending.done()
            release.set()
            with pytest.raises(Exception, match="unaccounted transfers"):
                await asyncio.wait_for(pending, 2)
            assert retained_events
            assert retained_events[0].data == {"response": "still retained"}
        finally:
            release.set()
            await subscribers.flush_async()
            subscribers.deregister("custody-retained-copy")
    asyncio.run(run())


def test_wait_inside_emitting_context_is_refused_without_sealing_it():
    async def run():
        with owned_publications() as observer:
            with pytest.raises(RuntimeError, match="inside a producing context"):
                await wait_retired(observer)
            with pytest.raises(RuntimeError, match="nested publication custody"):
                with owned_publications():
                    pass
        await asyncio.wait_for(wait_retired(observer), 2)
    asyncio.run(run())
