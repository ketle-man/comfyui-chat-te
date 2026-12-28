"""Take turns with ComfyUI's prompt worker.

ComfyUI (v0.48+) lets only the holder of ``PromptExecutor.turn_holder`` execute
nodes. Everything a node may do to process-wide state -- load/unload models,
reset cast buffers, release ephemeral model states, handle ``POST /free`` -- is
safe only because nothing else runs meanwhile. Chat TE generates from an HTTP
thread, outside that scheme, so a node finishing mid-generation could reset
state the generation was still using.

``comfy_turn()`` makes Chat TE hold the turn while it touches models. It waits
until no workflow can progress (so it runs between workflows, not between the
nodes of one), and the prompt worker in turn waits for it.

A *synchronous* node that calls Chat TE over HTTP holds the turn while it waits
for our answer, so waiting forever would deadlock. The wait is therefore
bounded (CHAT_TE_MAX_WAIT seconds, default 300) and ends in TurnTimeoutError.

On ComfyUI versions without turns this is a no-op.
"""

import asyncio
import concurrent.futures
import contextlib
import functools
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

_executor = None
_loop = None


class TurnTimeoutError(RuntimeError):
    """ComfyUI stayed busy with a workflow for longer than the allowed wait."""


class ChatCancelled(RuntimeError):
    """The chat was stopped before it finished."""


def _max_wait():
    try:
        return max(1.0, float(os.environ.get("CHAT_TE_MAX_WAIT", "300")))
    except ValueError:
        return 300.0


def install():
    """Learn the worker's executor and event loop. The worker calls wait_for_start()
    on every pass of its loop, starting before the first prompt."""
    try:
        from execution import PromptExecutor
    except Exception:
        logger.warning("Chat TE: execution.PromptExecutor not importable; chat will not take turns with workflows")
        return
    original = getattr(PromptExecutor, "wait_for_start", None)
    if original is None or not hasattr(PromptExecutor, "can_start"):
        logger.info("Chat TE: this ComfyUI has no execution turns; chat will not wait for workflows")
        return
    if getattr(original, "_chat_te_turn", False):
        return

    @functools.wraps(original)
    async def wait_for_start(self):
        global _executor, _loop
        _executor, _loop = self, asyncio.get_running_loop()
        return await original(self)

    wait_for_start._chat_te_turn = True
    PromptExecutor.wait_for_start = wait_for_start


class _Turn:
    """Stands in for a PromptRun as the executor's turn_holder."""

    def __init__(self):
        self.lock = threading.Lock()
        self.granted = False
        self.abandoned = False


async def _acquire(executor, turn):
    async with executor.turn_changed:
        await executor.turn_changed.wait_for(lambda: turn.abandoned or executor.can_start())
        with turn.lock:
            if turn.abandoned:
                return
            turn.granted = True
            executor.turn_holder = turn


async def _release(executor, turn):
    if executor.turn_holder is turn:
        executor.turn_holder = None
    async with executor.turn_changed:
        executor.turn_changed.notify_all()


def _wait_for_grant(future, max_wait, cancel):
    """future.result(timeout=max_wait) that also ends when `cancel` is set."""
    deadline = time.monotonic() + max_wait
    while True:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            return future.result(timeout=remaining if cancel is None else min(0.2, remaining))
        except concurrent.futures.TimeoutError:
            if future.done() or time.monotonic() >= deadline:
                raise
            if cancel is not None and cancel.is_set():
                raise ChatCancelled("Stopped") from None


@contextlib.contextmanager
def comfy_turn(max_wait=None, cancel=None):
    """Hold ComfyUI's execution turn. Call from a worker thread, never from an event
    loop, and never while holding a lock that a node might need.

    cancel: optional threading.Event that ends the wait with ChatCancelled."""
    executor, loop = _executor, _loop
    if executor is None or loop is None or not loop.is_running():
        yield
        return

    turn = _Turn()
    max_wait = _max_wait() if max_wait is None else max_wait
    future = asyncio.run_coroutine_threadsafe(_acquire(executor, turn), loop)
    try:
        _wait_for_grant(future, max_wait, cancel)
    except BaseException as e:
        with turn.lock:
            # The turn may have been granted just as the wait ran out; then simply use it.
            turn.abandoned = not turn.granted
        if turn.abandoned:
            if future.done():
                raise
            # Wake the waiting coroutine so that it notices and ends.
            asyncio.run_coroutine_threadsafe(_release(executor, turn), loop)
            if isinstance(e, concurrent.futures.TimeoutError):
                raise TurnTimeoutError(
                    f"ComfyUI is still running a workflow (waited {max_wait:.0f} s). "
                    "Try again when it has finished."
                ) from None
            raise

    try:
        # A leftover interrupt belongs to the previous workflow. In-flight runs keep their
        # own flag and restore it when they take the turn back.
        import comfy.model_management

        comfy.model_management.interrupt_current_processing(False)
        yield
    finally:
        asyncio.run_coroutine_threadsafe(_release(executor, turn), loop)
