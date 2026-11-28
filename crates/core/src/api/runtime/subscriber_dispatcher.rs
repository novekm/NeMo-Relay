// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Asynchronous subscriber delivery for native targets.

use crate::api::event::{Event, EventSanitizeFields};
use crate::api::registry::{EventMetadataInjector, Guardrail};
use crate::api::runtime::scope_stack::{active_event_trace_context, active_event_uuid};
use crate::api::runtime::{
    EventSanitizeFn, EventSubscriberFn, NemoRelayContextState, ScopeStackHandle,
};
use crate::api::shared::snapshot_event_metadata_injectors;
use crate::error::{FlowError, Result};
use std::any::Any;
use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Default)]
struct PublicationCustodyState {
    process_id: u32,
    roots: AtomicUsize,
    sealed: AtomicBool,
    unknown_transfer: AtomicBool,
    changed: tokio::sync::Notify,
    owned_execution_callbacks: std::sync::Mutex<Vec<std::sync::Weak<
        <crate::api::runtime::LlmExecutionFn as std::ops::Deref>::Target,
    >>>,
}

#[doc(hidden)]
pub struct PublicationRetention(Arc<PublicationCustodyState>);

impl PublicationRetention {
    fn new(state: Arc<PublicationCustodyState>) -> Self {
        state.roots.fetch_add(1, Ordering::AcqRel);
        Self(state)
    }
}

impl Drop for PublicationRetention {
    fn drop(&mut self) {
        self.0.roots.fetch_sub(1, Ordering::AcqRel);
        self.0.changed.notify_waiters();
    }
}

// An interrupted source-owned callback cannot leave a clean transfer result.
// This is driven only by the actual future/result path, never a caller receipt.
struct OwnedExecutionCall {
    retained: PublicationRetention,
    completed: bool,
}

impl Drop for OwnedExecutionCall {
    fn drop(&mut self) {
        if !self.completed {
            self.retained.0.unknown_transfer.store(true, Ordering::Release);
            self.retained.0.changed.notify_waiters();
        }
    }
}

/// Observation of one actual publication ownership graph, never an admission
/// or a whole-response disposal grant. The distinct emitter owns its root.
///
/// Opaque subscriber/codec transfers remain unknown. Neither successful calls,
/// global flush nor cancellation can clear that unknown state.
#[doc(hidden)]
#[derive(Clone)]
pub struct PublicationCustody(Arc<PublicationCustodyState>);

impl PublicationCustody {
    /// Check the actual current graph, never a serialized/name association.
    pub fn require_current(&self) -> Result<()> {
        if self.0.process_id != std::process::id()
            || self.0.sealed.load(Ordering::Acquire)
            || !native::current_custody_is(&self.0)
        {
            return Err(FlowError::InvalidArgument("publication transfer differs from its current producer graph".into()));
        }
        Ok(())
    }

    /// Retain an actual foreign payload holder. The holder must own the bytes
    /// or object, not merely an owner label or completion assertion.
    pub fn retain_payload(&self) -> Result<PublicationRetention> {
        self.require_current()?;
        Ok(PublicationRetention::new(self.0.clone()))
    }

    /// Foreign response conversion must name this exact actual graph.
    pub fn require_same(&self, other: &Self) -> Result<()> {
        self.require_current()?;
        if !Arc::ptr_eq(&self.0, &other.0) {
            return Err(FlowError::InvalidArgument("publication response belongs to another graph".into()));
        }
        Ok(())
    }
    /// Seal the producer side. Existing emitter/context/message roots must
    /// still actually drop before retirement can complete.
    pub fn seal(&self) {
        self.0.sealed.store(true, Ordering::Release);
        self.0.changed.notify_waiters();
    }

    /// Wait only for this graph's actual roots. This never flushes unrelated
    /// work or treats unknown callback copies as released. Cancellation of a
    /// waiter changes no ownership counter or producer state.
    pub async fn wait_retired(&self) -> Result<()> {
        if self.0.process_id != std::process::id() {
            return Err(FlowError::Internal("publication custody belongs to another process".into()));
        }
        loop {
            let changed = self.0.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.0.sealed.load(Ordering::Acquire)
                && self.0.roots.load(Ordering::Acquire) == 0
            {
                if self.0.unknown_transfer.load(Ordering::Acquire) {
                    return Err(FlowError::Internal(
                        "publication custody contains unaccounted transfers".into(),
                    ));
                }
                return Ok(());
            }
            changed.await;
        }
    }
}

/// A source-owned execution callback returns an actual retained response,
/// rather than claiming disposal through callback metadata or a boolean.
#[doc(hidden)]
pub struct OwnedLlmResponse {
    data: crate::json::Json,
    observer: PublicationCustody,
    _retained: PublicationRetention,
}

impl OwnedLlmResponse {
    pub fn new(observer: PublicationCustody, data: crate::json::Json) -> Result<Self> {
        let retained = observer.retain_payload()?;
        Ok(Self { data, observer, _retained: retained })
    }
}

#[doc(hidden)]
pub type OwnedLlmExecutionFn = Arc<dyn Fn(
    &str, crate::api::llm::LlmRequest, crate::api::runtime::LlmExecutionContext,
    crate::api::runtime::LlmExecutionNextFn,
) -> Pin<Box<dyn Future<Output = Result<OwnedLlmResponse>> + Send>> + Send + Sync>;

/// Bind a real typed payload transfer to this graph's exact callback object.
/// The source-owned callback must retain all its own payload copies; arbitrary
/// middleware stays opaque. This confers no provider/cache/native-ACK authority.
#[doc(hidden)]
pub fn owned_llm_execution(
    observer: &PublicationCustody,
    callable: OwnedLlmExecutionFn,
) -> Result<crate::api::runtime::LlmExecutionFn> {
    observer.require_current()?;
    let owner = Arc::downgrade(&observer.0);
    let wrapped: crate::api::runtime::LlmExecutionFn = Arc::new(move |name, request, context, next| {
        let owner = owner.clone();
        let callable = callable.clone();
        let name = name.to_owned();
        Box::pin(async move {
            let observer = PublicationCustody(owner.upgrade().ok_or_else(|| {
                FlowError::InvalidArgument("publication callback owner no longer exists".into())
            })?);
            let mut transfer = OwnedExecutionCall { retained: observer.retain_payload()?, completed: false };
            let response = callable(&name, request, context, next).await?;
            observer.require_same(&response.observer)?;
            // Move the actual Rust payload to the managed execution path;
            // queued End/context roots and C's output roots remain separate.
            transfer.completed = true;
            Ok(response.data)
        })
    });
    observer.0.owned_execution_callbacks.lock().unwrap_or_else(|e| e.into_inner())
        .push(Arc::downgrade(&wrapped));
    Ok(wrapped)
}

/// Account only the exact typed callback created above. Ordinary global and
/// scope-local callbacks can retain clones after returning and stay unknown.
#[doc(hidden)]
pub fn execution_callback_transfer(
    callable: &crate::api::runtime::LlmExecutionFn,
) -> Option<PublicationRetention> {
    native::execution_callback_transfer(callable)
}

/// Keep opaque callback/codec transfers unknown on the actual current graph.
/// No caller-provided receipt or boolean may clear this state.
#[doc(hidden)]
pub fn mark_unaccounted_publication_transfer() {
    native::mark_unaccounted_publication_transfer();
}

pub use native::PublicationEmitter;

/// Create separate observer and emitter identities. A retained observer owns
/// no payload; every actual emitter/context/queued message retains its root.
#[doc(hidden)]
pub fn publication_custody() -> Result<(PublicationCustody, Arc<PublicationEmitter>)> {
    native::publication_custody()
}

/// Foreign runtimes synchronize only a weak fallback; a stale thread-local
/// slot must not keep another completed task's emitter alive indefinitely.
#[doc(hidden)]
pub fn sync_thread_publication_emitter(emitter: Option<&Arc<PublicationEmitter>>) -> Result<()> {
    native::sync_thread_publication_emitter(emitter)
}

/// Binding-owned context captured when an event is emitted.
///
/// The dispatcher treats this value as opaque. Bindings can use it to carry
/// task-local state from synchronous emission into queued middleware.
pub type PublicationContext = Arc<dyn Any + Send + Sync>;

thread_local! {
    static THREAD_PUBLICATION_CONTEXT: RefCell<Option<PublicationContext>> = const { RefCell::new(None) };
}
tokio::task_local! {
    static TASK_PUBLICATION_CONTEXT: Option<PublicationContext>;
}

struct ThreadPublicationContextGuard(Option<PublicationContext>);

impl Drop for ThreadPublicationContextGuard {
    fn drop(&mut self) {
        THREAD_PUBLICATION_CONTEXT.with(|current| {
            current.replace(self.0.take());
        });
    }
}

fn current_publication_context() -> Option<PublicationContext> {
    TASK_PUBLICATION_CONTEXT
        .try_with(Clone::clone)
        .ok()
        .flatten()
        .or_else(|| THREAD_PUBLICATION_CONTEXT.with(|current| current.borrow().clone()))
}

/// Capture the current opaque binding publication context for a spawned task.
#[doc(hidden)]
pub fn capture_publication_context() -> Option<PublicationContext> {
    current_publication_context()
}

/// Run synchronous event emission with an opaque binding context snapshot.
#[doc(hidden)]
pub fn with_publication_context<T>(
    context: Option<PublicationContext>,
    f: impl FnOnce() -> T,
) -> T {
    let previous = THREAD_PUBLICATION_CONTEXT.with(|current| current.replace(context));
    let _guard = ThreadPublicationContextGuard(previous);
    f()
}

/// Run asynchronous event emission with an opaque binding context snapshot.
#[doc(hidden)]
pub async fn with_task_publication_context<F: Future>(
    context: Option<PublicationContext>,
    future: F,
) -> F::Output {
    TASK_PUBLICATION_CONTEXT.scope(context, future).await
}

/// Return a typed binding context while queued middleware is running.
#[doc(hidden)]
pub fn publication_context<T: Any + Send + Sync>() -> Option<Arc<T>> {
    current_publication_context()?.downcast().ok()
}

fn set_event_w3c_context(event: &mut Event, scope_stack: &ScopeStackHandle) {
    let active_context = (event.parent_uuid() == active_event_uuid())
        .then(active_event_trace_context)
        .flatten();
    let (traceparent, tracestate) = active_context
        .map(|context| {
            (
                Some(context.traceparent().to_owned()),
                context.tracestate().map(ToOwned::to_owned),
            )
        })
        .unwrap_or_else(|| {
            scope_stack
                .read()
                .ok()
                .map(|stack| stack.event_w3c_headers(event.parent_uuid()))
                .unwrap_or_default()
        });
    event.set_propagation_traceparent(traceparent);
    event.set_propagation_tracestate(tracestate);
}

pub(crate) type EventTransformFn = Box<
    dyn FnOnce(Event) -> Pin<Box<dyn Future<Output = Event> + Send + 'static>> + Send + 'static,
>;

/// Completion receipt for one queued subscriber delivery.
///
/// Unlike [`flush_subscribers`], this receipt waits only for sanitizer and
/// subscriber processing of the event that created it. Events queued later are
/// not part of the wait.
#[doc(hidden)]
pub struct SubscriberDelivery {
    completion: tokio::sync::oneshot::Receiver<()>,
}

impl SubscriberDelivery {
    fn completed() -> Self {
        let (completion_tx, completion) = tokio::sync::oneshot::channel();
        let _ = completion_tx.send(());
        Self { completion }
    }

    /// Wait until this event's subscriber delivery is complete.
    ///
    /// Do not call this from a subscriber, event-sanitizer, guardrail, or
    /// intercept callback. The dispatcher signals completion on its own
    /// thread, so waiting there creates a wait cycle.
    pub async fn wait(self) -> Result<()> {
        self.completion.await.map_err(|error| {
            FlowError::Internal(format!(
                "subscriber delivery completion channel closed: {error}"
            ))
        })
    }
}

mod native {
    use std::cell::{Cell, RefCell};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::sync::{Arc, Weak};

    use super::*;
    #[cfg(test)]
    use crate::api::runtime::scope_stack::current_scope_stack;
    use crate::api::runtime::scope_stack::{
        ScopeStackHandle, capture_thread_scope_stack, restore_thread_scope_stack,
        set_thread_scope_stack, snapshot_scope_stack, trace_context_for_managed_span,
        with_thread_active_event_trace_context,
    };
    use crate::error::FlowError;

    pub(super) enum DispatcherMessage {
        Deliver {
            event: Box<Event>,
            transform: Option<EventTransformFn>,
            injectors: Vec<EventMetadataInjector>,
            sanitizers: Vec<Guardrail<EventSanitizeFn>>,
            subscribers: Vec<EventSubscriberFn>,
            scope_stack: ScopeStackHandle,
            publication_context: Option<PublicationContext>,
            lineage: Option<PublicationPermit>,
            completion: Option<tokio::sync::oneshot::Sender<()>>,
        },
        Flush {
            done: Sender<()>,
            include_pending: bool,
        },
        RegisterPending {
            lineage: Arc<PublicationLineage>,
        },
        CompletePending {
            permit: PublicationPermit,
        },
        Barrier {
            publications: Receiver<Vec<DispatcherMessage>>,
            lineage: Option<PublicationPermit>,
        },
    }

    #[derive(Default)]
    pub(super) struct PublicationLineage {
        outstanding: AtomicUsize,
        pending_terminal: bool,
        custody: Option<Arc<PublicationCustodyState>>,
    }

    pub(super) struct PublicationPermit {
        lineage: Arc<PublicationLineage>,
        _retained: Option<PublicationRetention>,
    }

    impl PublicationPermit {
        pub(super) fn new(lineage: Arc<PublicationLineage>) -> Self {
            lineage.outstanding.fetch_add(1, Ordering::AcqRel);
            let retained = lineage.custody.as_ref().map(|state| PublicationRetention::new(state.clone()));
            Self { lineage, _retained: retained }
        }

        fn lineage(&self) -> Arc<PublicationLineage> {
            Arc::clone(&self.lineage)
        }
    }

    /// Actual producer token. Cloned foreign context references keep this same
    /// token alive; observation handles never own or retire it.
    pub struct PublicationEmitter {
        lineage: Arc<PublicationLineage>,
        _retained: PublicationRetention,
    }

    pub(super) fn publication_custody() -> Result<(PublicationCustody, Arc<PublicationEmitter>)> {
        // A restored foreign binding or an executing callback buffer outranks
        // the weak emitter fallback. Minting B here would charge its messages
        // and opaque transfers to A (including a legacy, unowned buffer).
        // Refuse before minting anything; never clear the installed A roots.
        if ASYNC_PUBLICATION_BUFFER.try_with(|_| ()).is_ok()
            || THREAD_PUBLICATION_BUFFER.with(|buffer| buffer.borrow().is_some())
            || TASK_PUBLICATION_LINEAGE.try_with(|_| ()).is_ok()
            || THREAD_PUBLICATION_LINEAGE.with(|lineage| lineage.borrow().is_some())
            || THREAD_PUBLICATION_EMITTER.with(|emitter| {
                emitter.borrow().as_ref().and_then(Weak::upgrade).is_some()
            })
        {
            return Err(FlowError::InvalidArgument(
                "publication custody conflicts with an installed native publication context".into(),
            ));
        }
        let state = Arc::new(PublicationCustodyState {
            process_id: std::process::id(),
            ..Default::default()
        });
        let lineage = Arc::new(PublicationLineage {
            custody: Some(state.clone()),
            ..Default::default()
        });
        let emitter = Arc::new(PublicationEmitter {
            lineage,
            _retained: PublicationRetention::new(state.clone()),
        });
        Ok((PublicationCustody(state), emitter))
    }

    pub(super) fn sync_thread_publication_emitter(emitter: Option<&Arc<PublicationEmitter>>) -> Result<()> {
        // Explicit foreign scope/thread bindings retain their own buffers
        // until restored. Synchronizing a Python ContextVar must not retire
        // those independently captured roots.
        if let Some(emitter) = emitter {
            let matches = |lineage: Option<&Arc<PublicationLineage>>| {
                lineage.and_then(|lineage| lineage.custody.as_ref())
                    .is_some_and(|state| Arc::ptr_eq(state, &emitter._retained.0))
            };
            let compatible = ASYNC_PUBLICATION_BUFFER.try_with(|buffer| matches(buffer.lineage.as_ref())).unwrap_or(true)
                && THREAD_PUBLICATION_BUFFER.with(|slot| slot.borrow().as_ref().map_or(true, |buffer| matches(buffer.lineage.as_ref())))
                && TASK_PUBLICATION_LINEAGE.try_with(|lineage| matches(Some(lineage))).unwrap_or(true)
                && THREAD_PUBLICATION_LINEAGE.with(|slot| slot.borrow().as_ref().map_or(true, |lineage| matches(Some(lineage))));
            if !compatible {
                emitter._retained.0.unknown_transfer.store(true, Ordering::Release);
                emitter._retained.0.changed.notify_waiters();
                return Err(FlowError::InvalidArgument("publication emitter conflicts with an installed native publication context".into()));
            }
        }
        THREAD_PUBLICATION_EMITTER.with(|slot| slot.replace(emitter.map(Arc::downgrade)));
        Ok(())
    }

    pub(super) fn current_custody_is(state: &Arc<PublicationCustodyState>) -> bool {
        current_publication_lineage().and_then(|lineage| lineage.custody.clone())
            .is_some_and(|current| Arc::ptr_eq(&current, state))
    }

    pub(super) fn execution_callback_transfer(
        callable: &crate::api::runtime::LlmExecutionFn,
    ) -> Option<PublicationRetention> {
        let state = current_publication_lineage()?.custody.clone()?;
        let mut callbacks = state.owned_execution_callbacks.lock().unwrap_or_else(|e| e.into_inner());
        callbacks.retain(|callback| callback.strong_count() != 0);
        let owned = callbacks.iter().filter_map(Weak::upgrade).any(|callback| Arc::ptr_eq(&callback, callable));
        drop(callbacks);
        if !owned {
            state.unknown_transfer.store(true, Ordering::Release);
            state.changed.notify_waiters();
        }
        Some(PublicationRetention::new(state))
    }

    fn current_publication_emitter() -> Option<Arc<PublicationEmitter>> {
        if let Ok(emitter) = ASYNC_PUBLICATION_BUFFER.try_with(|buffer| buffer.owned_emitter.clone()) {
            return emitter;
        }
        if let Some(emitter) = THREAD_PUBLICATION_BUFFER.with(|slot| slot.borrow().as_ref().map(|buffer| buffer.owned_emitter.clone())) {
            return emitter;
        }
        THREAD_PUBLICATION_EMITTER.with(|slot| slot.borrow().as_ref().and_then(Weak::upgrade))
    }

    pub(super) fn mark_unaccounted_publication_transfer() {
        if let Some(state) = current_publication_lineage().and_then(|lineage| lineage.custody.clone()) {
            state.unknown_transfer.store(true, Ordering::Release);
            state.changed.notify_waiters();
        }
    }

    impl Drop for PublicationPermit {
        fn drop(&mut self) {
            self.lineage.outstanding.fetch_sub(1, Ordering::AcqRel);
        }
    }

    type DispatcherState = Option<std::result::Result<Sender<DispatcherMessage>, String>>;
    type SanitizerRuntimeState = Option<std::result::Result<tokio::runtime::Runtime, String>>;
    type BackgroundPublicationState = Option<std::result::Result<tokio::runtime::Runtime, String>>;

    /// Opaque routing handle for publications emitted on foreign callback threads.
    #[derive(Clone)]
    pub struct PublicationBuffer {
        messages: Arc<Mutex<Option<Vec<DispatcherMessage>>>>,
        lineage: Option<Arc<PublicationLineage>>,
        owned_emitter: Option<Arc<PublicationEmitter>>,
        _retained: Option<Arc<PublicationRetention>>,
    }

    impl PublicationBuffer {
        fn new(messages: Option<Vec<DispatcherMessage>>) -> Self {
            let lineage = current_publication_lineage();
            let retained = lineage.as_ref().and_then(|lineage| lineage.custody.clone())
                .map(PublicationRetention::new).map(Arc::new);
            Self {
                messages: Arc::new(Mutex::new(messages)),
                lineage,
                owned_emitter: current_publication_emitter(),
                _retained: retained,
            }
        }

        fn enabled() -> Self {
            Self::new(Some(Vec::new()))
        }

        fn push(
            &self,
            message: DispatcherMessage,
        ) -> std::result::Result<(), Box<DispatcherMessage>> {
            let mut messages = self
                .messages
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            match messages.as_mut() {
                Some(messages) => {
                    messages.push(message);
                    Ok(())
                }
                None => Err(Box::new(message)),
            }
        }

        fn take(&self) -> Vec<DispatcherMessage> {
            self.messages
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .take()
                .unwrap_or_default()
        }

        pub(super) fn is_active(&self) -> bool {
            self.messages
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .is_some()
        }
    }

    struct ProcessState {
        dispatcher: Mutex<DispatcherState>,
        sanitizer_runtime: Mutex<SanitizerRuntimeState>,
        background_publications: Mutex<BackgroundPublicationState>,
        dispatcher_failure_logged: AtomicBool,
        sanitizer_runtime_failure_logged: AtomicBool,
        background_publication_failure_logged: AtomicBool,
    }

    impl ProcessState {
        fn new() -> Self {
            Self {
                dispatcher: Mutex::new(None),
                sanitizer_runtime: Mutex::new(None),
                background_publications: Mutex::new(None),
                dispatcher_failure_logged: AtomicBool::new(false),
                sanitizer_runtime_failure_logged: AtomicBool::new(false),
                background_publication_failure_logged: AtomicBool::new(false),
            }
        }
    }

    // Process states are intentionally never reclaimed after becoming active.
    // A forked child cannot safely drop the inherited state because another
    // vanished parent thread may have held one of its mutexes at fork time.
    static PROCESS_STATE: AtomicPtr<ProcessState> = AtomicPtr::new(std::ptr::null_mut());
    thread_local! {
        static IN_DISPATCHER: Cell<bool> = const { Cell::new(false) };
        static ON_PUBLICATION_EXECUTOR: Cell<bool> = const { Cell::new(false) };
        static PREPARED_FORK_STATE: Cell<*mut ProcessState> = const { Cell::new(std::ptr::null_mut()) };
        static THREAD_PUBLICATION_BUFFER: RefCell<Option<PublicationBuffer>> = const { RefCell::new(None) };
        static THREAD_PUBLICATION_LINEAGE: RefCell<Option<Arc<PublicationLineage>>> = const { RefCell::new(None) };
        static THREAD_PUBLICATION_EMITTER: RefCell<Option<Weak<PublicationEmitter>>> = const { RefCell::new(None) };
    }
    tokio::task_local! {
        static ASYNC_PUBLICATION_BUFFER: PublicationBuffer;
        static TASK_PUBLICATION_LINEAGE: Arc<PublicationLineage>;
    }

    struct DispatchGuard;
    struct ThreadPublicationBufferGuard(Option<PublicationBuffer>);
    struct ThreadPublicationLineageGuard(Option<Arc<PublicationLineage>>);

    pub(crate) struct AsyncPublication {
        pub(super) sender: Sender<Vec<DispatcherMessage>>,
    }

    pub(crate) struct PendingPublication {
        sender: Sender<DispatcherMessage>,
        permit: Option<PublicationPermit>,
    }

    impl Drop for PendingPublication {
        fn drop(&mut self) {
            let Some(permit) = self.permit.take() else {
                return;
            };
            let lineage = permit.lineage();
            if let Err(error) = self.sender.send(DispatcherMessage::CompletePending { permit }) {
                if let Some(state) = &lineage.custody {
                    state.unknown_transfer.store(true, Ordering::Release);
                    state.changed.notify_waiters();
                }
                drop(error);
            }
        }
    }

    fn process_state() -> &'static ProcessState {
        let mut state = PROCESS_STATE.load(Ordering::Acquire);
        if state.is_null() {
            let fresh = Box::into_raw(Box::new(ProcessState::new()));
            match PROCESS_STATE.compare_exchange(
                std::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => state = fresh,
                Err(existing) => {
                    state = existing;
                    unsafe { drop(Box::from_raw(fresh)) };
                }
            }
        }
        unsafe { &*state }
    }

    impl DispatchGuard {
        fn enter() -> Self {
            IN_DISPATCHER.with(|flag| flag.set(true));
            Self
        }
    }

    impl Drop for DispatchGuard {
        fn drop(&mut self) {
            IN_DISPATCHER.with(|flag| flag.set(false));
        }
    }

    impl Drop for ThreadPublicationBufferGuard {
        fn drop(&mut self) {
            THREAD_PUBLICATION_BUFFER.with(|current| {
                current.replace(self.0.take());
            });
        }
    }

    impl Drop for ThreadPublicationLineageGuard {
        fn drop(&mut self) {
            THREAD_PUBLICATION_LINEAGE.with(|current| {
                current.replace(self.0.take());
            });
        }
    }

    fn current_publication_lineage() -> Option<Arc<PublicationLineage>> {
        let current = ASYNC_PUBLICATION_BUFFER
            .try_with(|buffer| buffer.lineage.clone())
            .ok()
            .flatten()
            .or_else(|| {
                THREAD_PUBLICATION_BUFFER.with(|buffer| {
                    buffer
                        .borrow()
                        .as_ref()
                        .and_then(|buffer| buffer.lineage.clone())
                })
            })
            .or_else(|| TASK_PUBLICATION_LINEAGE.try_with(Arc::clone).ok())
            .or_else(|| THREAD_PUBLICATION_LINEAGE.with(|lineage| lineage.borrow().clone()))
            .or_else(|| current_publication_emitter().map(|emitter| emitter.lineage.clone()));
        // A low-level explicit native restore during an active body must not
        // make the displaced body's opaque copies appear clean either.
        if let Some(emitter) = THREAD_PUBLICATION_EMITTER.with(|slot| slot.borrow().as_ref().and_then(Weak::upgrade)) {
            if current.as_ref().is_some_and(|lineage| {
                lineage.custody.as_ref().map_or(true, |state| !Arc::ptr_eq(state, &emitter._retained.0))
            }) {
                emitter._retained.0.unknown_transfer.store(true, Ordering::Release);
                emitter._retained.0.changed.notify_waiters();
                if let Some(state) = current.as_ref().and_then(|lineage| lineage.custody.as_ref()) {
                    state.unknown_transfer.store(true, Ordering::Release);
                    state.changed.notify_waiters();
                }
            }
        }
        current
    }

    fn with_publication_lineage<T>(lineage: Arc<PublicationLineage>, f: impl FnOnce() -> T) -> T {
        let previous = THREAD_PUBLICATION_LINEAGE.with(|current| current.replace(Some(lineage)));
        let _guard = ThreadPublicationLineageGuard(previous);
        f()
    }

    fn attach_publication_lineage(
        message: &mut DispatcherMessage,
        inherited: Option<&Arc<PublicationLineage>>,
    ) -> Arc<PublicationLineage> {
        let current = inherited
            .cloned()
            .or_else(current_publication_lineage)
            .unwrap_or_default();
        match message {
            DispatcherMessage::Deliver { lineage, .. }
            | DispatcherMessage::Barrier { lineage, .. } => {
                if let Some(permit) = lineage {
                    permit.lineage()
                } else {
                    *lineage = Some(PublicationPermit::new(Arc::clone(&current)));
                    current
                }
            }
            DispatcherMessage::Flush { .. }
            | DispatcherMessage::RegisterPending { .. }
            | DispatcherMessage::CompletePending { .. } => current,
        }
    }

    fn immutable_scope_stack(scope_stack: &ScopeStackHandle) -> Option<ScopeStackHandle> {
        match snapshot_scope_stack(scope_stack) {
            Ok(scope_stack) => Some(scope_stack),
            Err(error) => {
                mark_unaccounted_publication_transfer();
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "subscriber_scope_snapshot_failed";
                    "Queued publication could not snapshot its emitting scope stack: {error}"
                );
                None
            }
        }
    }

    #[cfg(test)]
    pub(super) fn block_on_sanitizer_future<F: Future>(
        future: F,
    ) -> std::result::Result<F::Output, String> {
        let mut runtime = process_state()
            .sanitizer_runtime
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let runtime = runtime.get_or_insert_with(build_sanitizer_runtime);
        runtime
            .as_ref()
            .map(|runtime| runtime.block_on(future))
            .map_err(Clone::clone)
    }

    fn build_sanitizer_runtime() -> std::result::Result<tokio::runtime::Runtime, String> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| error.to_string())
    }

    fn build_sanitizer_invocation_runtime() -> std::result::Result<tokio::runtime::Runtime, String>
    {
        let runtime = process_state()
            .sanitizer_runtime
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(Err(error)) = runtime.as_ref() {
            return Err(error.clone());
        }
        drop(runtime);
        build_sanitizer_runtime()
    }

    /// Reuse drivers across one event's middleware stages, but never across events.
    /// Shutting down without waiting cancels detached async tasks and lets detached
    /// blocking work finish without stalling subscriber delivery.
    #[derive(Default)]
    struct EventMiddlewareRuntime(Option<std::result::Result<tokio::runtime::Runtime, String>>);

    impl EventMiddlewareRuntime {
        fn get(&mut self) -> std::result::Result<&tokio::runtime::Runtime, String> {
            self.0
                .get_or_insert_with(build_sanitizer_invocation_runtime)
                .as_ref()
                .map_err(Clone::clone)
        }
    }

    impl Drop for EventMiddlewareRuntime {
        fn drop(&mut self) {
            if let Some(Ok(runtime)) = self.0.take() {
                runtime.shutdown_background();
            }
        }
    }

    fn start_background_publication_executor()
    -> std::result::Result<tokio::runtime::Runtime, String> {
        // One worker keeps finalization serial while a blocking flush can hand it off.
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("nemo-relay-background-publication")
            .on_thread_start(|| ON_PUBLICATION_EXECUTOR.with(|flag| flag.set(true)))
            .enable_all()
            .build()
            .map_err(|error| error.to_string())
    }

    pub(super) fn spawn_background_publication<F>(future: F) -> bool
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let state = process_state();
        let mut executor = state
            .background_publications
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        match executor.get_or_insert_with(start_background_publication_executor) {
            Ok(runtime) => {
                runtime.spawn(future);
                true
            }
            Err(error)
                if !state
                    .background_publication_failure_logged
                    .swap(true, Ordering::AcqRel) =>
            {
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "background_publication_executor_failed";
                    "Background publication executor failed to start: {error}"
                );
                false
            }
            Err(_) => false,
        }
    }

    #[cfg(test)]
    pub(super) fn dispatch_event(event: &Event, subscribers: &[EventSubscriberFn]) -> bool {
        if subscribers.is_empty() {
            return true;
        }
        let Some(scope_stack) = immutable_scope_stack(&current_scope_stack()) else {
            return false;
        };
        let mut event = event.clone();
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: None,
            injectors: snapshot_event_metadata_injectors(&scope_stack),
            sanitizers: Vec::new(),
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            lineage: None,
            completion: None,
        };
        send_dispatch_message(message)
    }

    pub(super) fn dispatch_sanitized_event(
        mut event: Event,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        subscribers: &[EventSubscriberFn],
        scope_stack: ScopeStackHandle,
    ) -> bool {
        if !subscribers.is_empty() || !sanitizers.is_empty() {
            mark_unaccounted_publication_transfer();
        }
        if subscribers.is_empty() {
            return true;
        }
        let Some(scope_stack) = immutable_scope_stack(&scope_stack) else {
            return false;
        };
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let injectors = snapshot_event_metadata_injectors(&scope_stack);
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: None,
            injectors,
            sanitizers,
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            lineage: None,
            completion: None,
        };
        enqueue_dispatch_message(message)
    }

    pub(super) fn dispatch_sanitized_event_with_delivery(
        mut event: Event,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        subscribers: &[EventSubscriberFn],
        scope_stack: ScopeStackHandle,
    ) -> Result<SubscriberDelivery> {
        if !subscribers.is_empty() || !sanitizers.is_empty() {
            mark_unaccounted_publication_transfer();
        }
        if subscribers.is_empty() {
            return Ok(SubscriberDelivery::completed());
        }
        let Some(scope_stack) = immutable_scope_stack(&scope_stack) else {
            return Err(FlowError::Internal(
                "failed to snapshot scope stack for subscriber delivery".into(),
            ));
        };
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let injectors = snapshot_event_metadata_injectors(&scope_stack);
        let (completion_tx, completion) = tokio::sync::oneshot::channel();
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: None,
            injectors,
            sanitizers,
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            lineage: None,
            completion: Some(completion_tx),
        };
        if !enqueue_dispatch_message(message) {
            return Err(FlowError::Internal(
                "failed to queue tracked subscriber delivery".into(),
            ));
        }
        Ok(SubscriberDelivery { completion })
    }

    pub(super) fn dispatch_reserved_sanitized_event(
        mut event: Event,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        subscribers: &[EventSubscriberFn],
        scope_stack: ScopeStackHandle,
    ) -> bool {
        if !subscribers.is_empty() || !sanitizers.is_empty() {
            mark_unaccounted_publication_transfer();
        }
        if subscribers.is_empty() {
            return true;
        }
        let Some(scope_stack) = immutable_scope_stack(&scope_stack) else {
            return false;
        };
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let injectors = snapshot_event_metadata_injectors(&scope_stack);
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: None,
            injectors,
            sanitizers,
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            lineage: None,
            completion: None,
        };
        enqueue_dispatch_message(message)
    }

    pub(super) fn dispatch_transformed_event(
        mut event: Event,
        transform: EventTransformFn,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        subscribers: &[EventSubscriberFn],
        scope_stack: ScopeStackHandle,
    ) -> bool {
        if !subscribers.is_empty() || !sanitizers.is_empty() {
            mark_unaccounted_publication_transfer();
        }
        let Some(scope_stack) = immutable_scope_stack(&scope_stack) else {
            return false;
        };
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let injectors = snapshot_event_metadata_injectors(&scope_stack);
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: Some(transform),
            injectors,
            sanitizers,
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            lineage: None,
            completion: None,
        };
        enqueue_dispatch_message(message)
    }

    /// Reserve a FIFO position for publications produced by an async task.
    /// A later flush waits for the task and drains its buffered publications
    /// at the reserved position before acknowledging the flush.
    pub(super) fn register_async_publication() -> Option<AsyncPublication> {
        let (publication_tx, publication_rx) = mpsc::channel();
        enqueue_dispatch_message(DispatcherMessage::Barrier {
            publications: publication_rx,
            lineage: None,
        })
        .then_some(AsyncPublication {
            sender: publication_tx,
        })
    }

    /// Track asynchronous work without blocking unrelated dispatcher delivery.
    ///
    /// A flush observed after this registration waits until the returned handle
    /// is dropped. Dropping the handle queues completion behind any terminal
    /// publications sent by that work.
    pub(super) fn register_pending_publication() -> Option<PendingPublication> {
        let sender = match dispatcher_sender() {
            Ok(sender) => sender,
            Err(_) => {
                mark_unaccounted_publication_transfer();
                return None;
            }
        };
        let lineage = Arc::new(PublicationLineage {
            outstanding: AtomicUsize::new(0),
            pending_terminal: true,
            custody: current_publication_lineage().and_then(|lineage| lineage.custody.clone()),
        });
        let permit = PublicationPermit::new(Arc::clone(&lineage));
        if sender.send(DispatcherMessage::RegisterPending { lineage }).is_err() {
            mark_unaccounted_publication_transfer();
            return None;
        }
        Some(PendingPublication {
            sender,
            permit: Some(permit),
        })
    }

    pub(super) async fn with_pending_publication<F: Future>(
        pending: Option<PendingPublication>,
        future: F,
    ) -> F::Output {
        let Some(pending) = pending else {
            return future.await;
        };
        let output = match pending.permit.as_ref().map(PublicationPermit::lineage) {
            Some(lineage) => TASK_PUBLICATION_LINEAGE.scope(lineage, future).await,
            None => future.await,
        };
        drop(pending);
        output
    }

    fn flush_subscribers_inner(include_pending: bool, started: Option<Sender<()>>) -> Result<()> {
        if in_dispatcher_callback() {
            return Ok(());
        }
        let sender = {
            let dispatcher = process_state()
                .dispatcher
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            let Some(sender_result) = dispatcher.as_ref() else {
                return Ok(());
            };
            sender_result
                .as_ref()
                .map_err(|error| FlowError::Internal(error.clone()))?
                .clone()
        };
        // A pending publication's own work must not wait on unfinished terminal publications.
        let include_pending = include_pending
            && !current_publication_lineage().is_some_and(|lineage| lineage.pending_terminal);
        let (done_tx, done_rx) = mpsc::channel();
        sender
            .send(DispatcherMessage::Flush {
                done: done_tx,
                include_pending,
            })
            .map_err(|error| {
                FlowError::Internal(format!("failed to queue subscriber flush: {error}"))
            })?;
        if let Some(started) = started {
            let _ = started.send(());
        }
        let acknowledged = if ON_PUBLICATION_EXECUTOR.with(Cell::get) {
            // The publications this flush waits on may need the executor.
            tokio::task::block_in_place(|| done_rx.recv())
        } else {
            done_rx.recv()
        };
        acknowledged
            .map_err(|error| FlowError::Internal(format!("subscriber flush failed: {error}")))?;
        Ok(())
    }

    pub(super) fn flush_subscribers() -> Result<()> {
        flush_subscribers_inner(true, None)
    }

    pub(super) fn flush_subscribers_with_started_signal(started: Sender<()>) -> Result<()> {
        flush_subscribers_inner(true, Some(started))
    }

    pub(super) fn flush_queued_subscribers() -> Result<()> {
        flush_subscribers_inner(false, None)
    }

    pub(super) fn in_dispatcher_callback() -> bool {
        IN_DISPATCHER.with(Cell::get)
            || ASYNC_PUBLICATION_BUFFER.try_with(|_| ()).is_ok()
            || THREAD_PUBLICATION_BUFFER.with(|buffer| {
                buffer
                    .borrow()
                    .as_ref()
                    .is_some_and(PublicationBuffer::is_active)
            })
    }

    pub(super) fn capture_nested_publication_buffer() -> Option<PublicationBuffer> {
        ASYNC_PUBLICATION_BUFFER
            .try_with(Clone::clone)
            .ok()
            .filter(|buffer| buffer.is_active() || buffer._retained.is_some())
            .or_else(|| {
                THREAD_PUBLICATION_BUFFER
                    .with(|buffer| buffer.borrow().clone())
                    .filter(|buffer| buffer.is_active() || buffer._retained.is_some())
            })
            .or_else(|| {
                let lineage = current_publication_lineage()?;
                let state = lineage.custody.clone()?;
                Some(PublicationBuffer {
                    messages: Arc::new(Mutex::new(None)),
                    lineage: Some(lineage),
                    _retained: Some(Arc::new(PublicationRetention::new(state))),
                    owned_emitter: current_publication_emitter(),
                })
            })
    }

    pub(super) fn with_nested_publication_buffer<T>(
        buffer: Option<PublicationBuffer>,
        f: impl FnOnce() -> T,
    ) -> T {
        let previous = THREAD_PUBLICATION_BUFFER.with(|current| current.replace(buffer));
        let _guard = ThreadPublicationBufferGuard(previous);
        f()
    }

    pub(super) fn sync_thread_publication_buffer(buffer: Option<PublicationBuffer>) {
        THREAD_PUBLICATION_BUFFER.with(|current| {
            current.replace(buffer);
        });
    }

    pub(super) async fn with_task_nested_publication_buffer<F: Future>(
        buffer: Option<PublicationBuffer>,
        future: F,
    ) -> F::Output {
        match buffer {
            Some(buffer) => ASYNC_PUBLICATION_BUFFER.scope(buffer, future).await,
            None => future.await,
        }
    }

    pub(super) async fn with_async_publication_context<F: Future>(
        publication: Option<AsyncPublication>,
        future: F,
    ) -> F::Output {
        if ASYNC_PUBLICATION_BUFFER.try_with(|_| ()).is_ok() {
            future.await
        } else {
            let buffer = PublicationBuffer::new(publication.as_ref().map(|_| Vec::new()));
            let output = ASYNC_PUBLICATION_BUFFER.scope(buffer.clone(), future).await;
            if let Some(publication) = publication {
                if let Err(error) = publication.sender.send(buffer.take()) {
                    if let Some(state) = buffer.lineage.as_ref().and_then(|lineage| lineage.custody.as_ref()) {
                        state.unknown_transfer.store(true, Ordering::Release);
                        state.changed.notify_waiters();
                    }
                    drop(error);
                }
            }
            output
        }
    }

    pub(super) fn dispatcher_sender() -> std::result::Result<Sender<DispatcherMessage>, String> {
        let mut dispatcher = process_state()
            .dispatcher
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        dispatcher.get_or_insert_with(start_dispatcher).clone()
    }

    fn send_dispatch_message(mut message: DispatcherMessage) -> bool {
        let lineage = attach_publication_lineage(&mut message, None);
        let unknown = || {
            if let Some(state) = &lineage.custody {
                state.unknown_transfer.store(true, Ordering::Release);
                state.changed.notify_waiters();
            }
        };
        if let DispatcherMessage::Deliver { subscribers, sanitizers, injectors, .. } = &message {
            if !subscribers.is_empty() || !sanitizers.is_empty() || !injectors.is_empty() {
                unknown();
            }
        }
        match dispatcher_sender() {
            Ok(sender) => match sender.send(message) {
                Ok(()) => true,
                Err(error) => {
                    // Record unknown before dropping the undelivered owned
                    // message/permit. Counter zero must not race success.
                    unknown();
                    drop(error);
                    log::warn!(
                        target: "nemo_relay.runtime",
                        event = "subscriber_event_dropped",
                        reason = "dispatcher_disconnected";
                        "Subscriber event was dropped because the dispatcher stopped"
                    );
                    false
                }
            },
            Err(error)
                if !process_state()
                    .dispatcher_failure_logged
                    .swap(true, Ordering::AcqRel) =>
            {
                unknown();
                drop(message);
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "subscriber_dispatcher_failed";
                    "Subscriber dispatcher failed to start: {error}"
                );
                false
            }
            Err(_) => {
                unknown();
                drop(message);
                false
            }
        }
    }

    pub(super) fn enqueue_dispatch_message(mut message: DispatcherMessage) -> bool {
        attach_publication_lineage(&mut message, None);
        let message = if let Ok(buffer) = ASYNC_PUBLICATION_BUFFER.try_with(Clone::clone) {
            match buffer.push(message) {
                Ok(()) => return true,
                Err(message) => *message,
            }
        } else {
            message
        };
        let message = if let Some(buffer) =
            THREAD_PUBLICATION_BUFFER.with(|buffer| buffer.borrow().clone())
        {
            match buffer.push(message) {
                Ok(()) => return true,
                Err(message) => *message,
            }
        } else {
            message
        };
        send_dispatch_message(message)
    }

    fn start_dispatcher() -> std::result::Result<Sender<DispatcherMessage>, String> {
        let (tx, rx) = mpsc::channel::<DispatcherMessage>();
        let sender = std::thread::Builder::new()
            .name("nemo-relay-subscriber-dispatcher".into())
            .spawn(move || run_dispatcher(rx))
            .map(|_| tx)
            .map_err(|error| error.to_string());
        if sender.is_ok() {
            log::info!(
                target: "nemo_relay.runtime",
                event = "subscriber_dispatcher_started";
                "Subscriber dispatcher started"
            );
        }
        sender
    }

    pub(super) struct PendingFlush {
        pub(super) done: Sender<()>,
        pub(super) lineages: Vec<Arc<PublicationLineage>>,
    }

    #[derive(Default)]
    pub(super) struct DispatcherLoopState {
        pub(super) active_lineages: Vec<Weak<PublicationLineage>>,
        pub(super) pending_flushes: Vec<PendingFlush>,
    }

    impl DispatcherLoopState {
        fn register(&mut self, lineage: &Arc<PublicationLineage>) {
            if !self.active_lineages.iter().any(|active| {
                active
                    .upgrade()
                    .is_some_and(|active| Arc::ptr_eq(&active, lineage))
            }) {
                self.active_lineages.push(Arc::downgrade(lineage));
            }
        }

        fn defer_or_complete_flush(&mut self, done: Sender<()>, include_pending: bool) {
            let lineages = self
                .active_lineages
                .iter()
                .filter_map(Weak::upgrade)
                .filter(|lineage| include_pending || !lineage.pending_terminal)
                .filter(|lineage| lineage.outstanding.load(Ordering::Acquire) > 0)
                .collect::<Vec<_>>();
            if lineages.is_empty() {
                let _ = done.send(());
            } else {
                self.pending_flushes.push(PendingFlush { done, lineages });
            }
        }

        pub(super) fn complete_ready_flushes(&mut self) {
            self.active_lineages.retain(|lineage| {
                lineage
                    .upgrade()
                    .is_some_and(|lineage| lineage.outstanding.load(Ordering::Acquire) > 0)
            });
            let ready = self
                .pending_flushes
                .iter()
                .take_while(|flush| {
                    flush
                        .lineages
                        .iter()
                        .all(|lineage| lineage.outstanding.load(Ordering::Acquire) == 0)
                })
                .count();
            for flush in self.pending_flushes.drain(..ready) {
                let _ = flush.done.send(());
            }
        }
    }

    fn run_dispatcher(rx: Receiver<DispatcherMessage>) {
        let mut state = DispatcherLoopState::default();
        while let Ok(message) = rx.recv() {
            handle_message(message, &mut state, None);
            state.complete_ready_flushes();
        }
    }

    fn handle_message(
        mut message: DispatcherMessage,
        state: &mut DispatcherLoopState,
        inherited: Option<&Arc<PublicationLineage>>,
    ) {
        let lineage = match message {
            DispatcherMessage::Flush {
                done,
                include_pending,
            } => {
                state.defer_or_complete_flush(done, include_pending);
                return;
            }
            DispatcherMessage::RegisterPending { lineage } => {
                state.register(&lineage);
                return;
            }
            DispatcherMessage::CompletePending { permit } => {
                state.register(&permit.lineage());
                drop(permit);
                return;
            }
            _ => attach_publication_lineage(&mut message, inherited),
        };
        state.register(&lineage);
        match message {
            DispatcherMessage::Deliver {
                event,
                transform,
                injectors,
                sanitizers,
                subscribers,
                scope_stack,
                publication_context,
                lineage: permit,
                completion,
            } => {
                let nested_publications = with_publication_lineage(Arc::clone(&lineage), || {
                    deliver_event(
                        event,
                        transform,
                        injectors,
                        sanitizers,
                        subscribers,
                        scope_stack,
                        publication_context,
                    )
                });
                drop(permit);
                for publication in nested_publications {
                    handle_message(publication, state, Some(&lineage));
                }
                if let Some(completion) = completion {
                    let _ = completion.send(());
                }
            }
            DispatcherMessage::Barrier {
                publications,
                lineage: permit,
            } => {
                if let Ok(publications) = publications.recv() {
                    for publication in publications {
                        handle_message(publication, state, Some(&lineage));
                    }
                } else if let Some(state) = &lineage.custody {
                    state.unknown_transfer.store(true, Ordering::Release);
                    state.changed.notify_waiters();
                }
                drop(permit);
            }
            DispatcherMessage::Flush { .. }
            | DispatcherMessage::RegisterPending { .. }
            | DispatcherMessage::CompletePending { .. } => unreachable!(),
        }
        state.complete_ready_flushes();
    }

    fn deliver_event(
        event: Box<Event>,
        transform: Option<EventTransformFn>,
        injectors: Vec<EventMetadataInjector>,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        subscribers: Vec<EventSubscriberFn>,
        scope_stack: ScopeStackHandle,
        publication_context: Option<PublicationContext>,
    ) -> Vec<DispatcherMessage> {
        let previous_scope_stack = capture_thread_scope_stack();
        set_thread_scope_stack(scope_stack);
        let _dispatch_guard = DispatchGuard::enter();
        let (event, nested_publications) = sanitize_event_snapshot(
            *event,
            transform,
            injectors,
            sanitizers,
            publication_context,
        );
        if let Some(event) = event {
            let deliver = || {
                for subscriber in subscribers {
                    if catch_unwind(AssertUnwindSafe(|| subscriber(&event))).is_err() {
                        log::error!(
                            target: "nemo_relay.runtime",
                            event = "subscriber_callback_panicked";
                            "Event subscriber callback panicked"
                        );
                    }
                }
            };
            if event.scope_type() == Some(crate::api::scope::ScopeType::Tool) {
                // Tool start/end snapshots can contain only the enclosing turn.
                // Derived marks must use the observed tool, including after it
                // closes. Continuation capture carries this binding to workers.
                let trace_context =
                    trace_context_for_managed_span(event.uuid(), event.parent_uuid()).ok();
                with_thread_active_event_trace_context(event.uuid(), trace_context, deliver);
            } else {
                deliver();
            }
        }
        restore_thread_scope_stack(previous_scope_stack);
        nested_publications
    }

    fn run_with_nested_publication_buffer<F: Future>(
        runtime: &tokio::runtime::Runtime,
        publication_context: Option<PublicationContext>,
        future: F,
    ) -> (std::thread::Result<F::Output>, Vec<DispatcherMessage>) {
        let buffer = PublicationBuffer::enabled();
        let output = catch_unwind(AssertUnwindSafe(|| {
            with_nested_publication_buffer(Some(buffer.clone()), || {
                with_publication_context(publication_context.clone(), || {
                    runtime.block_on(ASYNC_PUBLICATION_BUFFER.scope(
                        buffer.clone(),
                        TASK_PUBLICATION_CONTEXT.scope(publication_context, future),
                    ))
                })
            })
        }));
        (output, buffer.take())
    }

    fn inject_event_metadata_snapshot(
        event: Event,
        injectors: Vec<EventMetadataInjector>,
        publication_context: Option<PublicationContext>,
        middleware_runtime: &mut EventMiddlewareRuntime,
    ) -> (Event, Vec<DispatcherMessage>) {
        if injectors.is_empty() {
            return (event, Vec::new());
        }

        let state = process_state();
        let runtime = match middleware_runtime.get() {
            Ok(runtime) => runtime,
            Err(error) => {
                if !state
                    .sanitizer_runtime_failure_logged
                    .swap(true, Ordering::AcqRel)
                {
                    log::error!(
                        target: "nemo_relay.runtime",
                        event = "event_middleware_runtime_failed";
                        "Event middleware runtime failed: {error}"
                    );
                }
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "event_metadata_injector_runtime_failed";
                    "Event metadata injectors could not run; continuing without injection"
                );
                return (event, Vec::new());
            }
        };

        let fallback = event.clone();
        let (injected, nested_publications) = run_with_nested_publication_buffer(
            runtime,
            publication_context,
            NemoRelayContextState::event_metadata_injection_snapshot_chain(event, &injectors),
        );
        match injected {
            Ok(event) => (event, nested_publications),
            Err(_) => {
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "event_metadata_injector_chain_panicked";
                    "Event metadata injector chain panicked; continuing without injection"
                );
                (fallback, nested_publications)
            }
        }
    }

    /// Apply a transform, metadata injectors, and sanitizers on the dispatcher
    /// thread. A transform failure drops the event because it may be responsible
    /// for inserting the sanitized payload. Injector failures preserve the
    /// original Event. A sanitizer failure clears mutable observability fields.
    /// Stages share a lazy runtime whose shutdown cancels detached async work
    /// before subscriber delivery or the next event.
    pub(super) fn sanitize_event_snapshot(
        event: Event,
        transform: Option<EventTransformFn>,
        injectors: Vec<EventMetadataInjector>,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        publication_context: Option<PublicationContext>,
    ) -> (Option<Event>, Vec<DispatcherMessage>) {
        if !injectors.is_empty() || !sanitizers.is_empty() {
            mark_unaccounted_publication_transfer();
        }
        let state = process_state();
        let mut middleware_runtime = EventMiddlewareRuntime::default();
        let propagation_root_uuid = event.propagation_root_uuid();
        let propagation_parent_uuid = event.propagation_parent_uuid();
        let propagation_traceparent = event.propagation_traceparent().map(ToOwned::to_owned);
        let propagation_tracestate = event.propagation_tracestate().map(ToOwned::to_owned);
        let (mut transformed, mut nested_publications) = match transform {
            Some(transform) => {
                let runtime = match middleware_runtime.get() {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        if !state
                            .sanitizer_runtime_failure_logged
                            .swap(true, Ordering::AcqRel)
                        {
                            log::error!(
                                target: "nemo_relay.runtime",
                                event = "event_sanitizer_runtime_failed";
                                "Event sanitizer runtime failed: {error}"
                            );
                        }
                        log::error!(
                            target: "nemo_relay.runtime",
                            event = "event_transform_runtime_unavailable";
                            "Dropping an event because its required asynchronous transform could not run"
                        );
                        mark_unaccounted_publication_transfer();
                        return (None, Vec::new());
                    }
                };
                let (transformed, nested_publications) = run_with_nested_publication_buffer(
                    runtime,
                    publication_context.clone(),
                    async move { transform(event).await },
                );
                match transformed {
                    Ok(event) => (event, nested_publications),
                    Err(_) => {
                        log::error!(
                            target: "nemo_relay.runtime",
                            event = "event_transform_panicked";
                            "Event transform panicked; dropping the event"
                        );
                        mark_unaccounted_publication_transfer();
                        return (None, nested_publications);
                    }
                }
            }
            None => (event, Vec::new()),
        };
        transformed.set_propagation_root_uuid(propagation_root_uuid);
        transformed.set_propagation_parent_uuid(propagation_parent_uuid);
        transformed.set_propagation_traceparent(propagation_traceparent);
        transformed.set_propagation_tracestate(propagation_tracestate);
        let (injected, injector_publications) = inject_event_metadata_snapshot(
            transformed,
            injectors,
            publication_context.clone(),
            &mut middleware_runtime,
        );
        nested_publications.extend(injector_publications);
        if sanitizers.is_empty() {
            return (Some(injected), nested_publications);
        }
        let runtime = match middleware_runtime.get() {
            Ok(runtime) => runtime,
            Err(error) => {
                if !state
                    .sanitizer_runtime_failure_logged
                    .swap(true, Ordering::AcqRel)
                {
                    log::error!(
                        target: "nemo_relay.runtime",
                        event = "event_sanitizer_runtime_failed";
                        "Event sanitizer runtime failed: {error}"
                    );
                }
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "event_sanitizer_runtime_failed";
                    "Event sanitizers could not run; clearing observability fields before publication"
                );
                let mut cleared = injected;
                cleared.apply_sanitize_fields(EventSanitizeFields::default());
                return (Some(cleared), nested_publications);
            }
        };
        let fallback = injected.clone();
        let (sanitized, sanitizer_publications) = run_with_nested_publication_buffer(
            runtime,
            publication_context,
            NemoRelayContextState::event_sanitize_snapshot_chain(injected, &sanitizers),
        );
        nested_publications.extend(sanitizer_publications);
        let event = match sanitized {
            Ok(event) => Some(event),
            Err(_) => {
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "event_sanitizer_panicked";
                    "Event sanitizer panicked; clearing observability fields"
                );
                let mut cleared = fallback;
                cleared.apply_sanitize_fields(EventSanitizeFields::default());
                Some(cleared)
            }
        };
        (event, nested_publications)
    }

    pub(super) fn prepare_for_fork() {
        // Allocate the child's fresh state before fork. Do not lock active
        // dispatcher state here: a pending Python sanitizer may require the
        // forking event-loop thread to make progress.
        PREPARED_FORK_STATE.with(|prepared| {
            assert!(
                prepared.get().is_null(),
                "subscriber fork preparation is nested"
            );
            prepared.set(Box::into_raw(Box::new(ProcessState::new())));
        });
    }

    pub(super) fn resume_after_fork_parent() {
        PREPARED_FORK_STATE.with(|prepared| {
            let state = prepared.replace(std::ptr::null_mut());
            assert!(
                !state.is_null(),
                "subscriber fork parent hook ran without preparation"
            );
            unsafe { drop(Box::from_raw(state)) };
        });
    }

    pub(super) fn reset_after_fork_child() {
        // An inherited producer token cannot retire its parent's graph.
        let _ = sync_thread_publication_emitter(None);
        PREPARED_FORK_STATE.with(|prepared| {
            let state = prepared.replace(std::ptr::null_mut());
            assert!(
                !state.is_null(),
                "subscriber fork child hook ran without preparation"
            );
            PROCESS_STATE.store(state, Ordering::Release);
        });
    }

    #[cfg(test)]
    pub(super) fn set_sanitizer_runtime_failure_for_test(error: Option<&str>) {
        let state = process_state();
        let mut runtime = state
            .sanitizer_runtime
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *runtime = error.map(|error| Err(error.to_string()));
        state
            .sanitizer_runtime_failure_logged
            .store(false, Ordering::Release);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/subscriber_dispatcher_tests.rs"]
mod tests;

#[doc(hidden)]
pub use native::PublicationBuffer;

/// Capture the active nested-publication buffer for a foreign callback thread.
#[doc(hidden)]
pub fn capture_nested_publication_buffer() -> Option<PublicationBuffer> {
    native::capture_nested_publication_buffer()
}

/// Ordinary Python scope-stack synchronization preserves the legacy active
/// callback buffer only. A weak emitter fallback must not become an implicit
/// strong thread binding. Explicitly captured foreign bindings use the full
/// capture API and retain their roots until the binding is restored/dropped.
#[doc(hidden)]
pub fn capture_active_nested_publication_buffer() -> Option<PublicationBuffer> {
    native::capture_nested_publication_buffer().filter(native::PublicationBuffer::is_active)
}

/// Route synchronous publications on a foreign callback thread into the
/// dispatcher invocation that scheduled the callback.
#[doc(hidden)]
pub fn with_nested_publication_buffer<T>(
    buffer: Option<PublicationBuffer>,
    f: impl FnOnce() -> T,
) -> T {
    native::with_nested_publication_buffer(buffer, f)
}

/// Route publications from a foreign async callback task into the dispatcher
/// invocation that scheduled the callback.
#[doc(hidden)]
pub async fn with_task_nested_publication_buffer<F: Future>(
    buffer: Option<PublicationBuffer>,
    future: F,
) -> F::Output {
    native::with_task_nested_publication_buffer(buffer, future).await
}

/// Synchronize a foreign runtime's current callback publication buffer into
/// Relay's thread-local fallback.
#[doc(hidden)]
pub fn sync_thread_publication_buffer(buffer: Option<PublicationBuffer>) {
    native::sync_thread_publication_buffer(buffer);
}

#[cfg(test)]
pub(crate) fn block_on_sanitizer_future<F: Future>(
    future: F,
) -> std::result::Result<F::Output, String> {
    native::block_on_sanitizer_future(future)
}

/// Queue an event for subscriber delivery.
#[cfg(test)]
pub(crate) fn dispatch_event(event: &Event, subscribers: &[EventSubscriberFn]) -> bool {
    native::dispatch_event(event, subscribers)
}

/// Queue a snapshot for serial event sanitization followed by subscriber
/// delivery. Used by synchronous scope and mark APIs.
pub(crate) fn dispatch_sanitized_event(
    event: Event,
    sanitizers: Vec<Guardrail<EventSanitizeFn>>,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
) -> bool {
    native::dispatch_sanitized_event(event, sanitizers, subscribers, scope_stack)
}

pub(crate) fn dispatch_sanitized_event_with_delivery(
    event: Event,
    sanitizers: Vec<Guardrail<EventSanitizeFn>>,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
) -> Result<SubscriberDelivery> {
    native::dispatch_sanitized_event_with_delivery(event, sanitizers, subscribers, scope_stack)
}

/// Publish a stream-finalization event at its reserved FIFO position.
pub(crate) fn dispatch_reserved_sanitized_event(
    event: Event,
    sanitizers: Vec<Guardrail<EventSanitizeFn>>,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
) -> bool {
    native::dispatch_reserved_sanitized_event(event, sanitizers, subscribers, scope_stack)
}

/// Queue a snapshot for a middleware-specific asynchronous transformation,
/// followed by event sanitization and subscriber delivery.
pub(crate) fn dispatch_transformed_event(
    event: Event,
    transform: EventTransformFn,
    sanitizers: Vec<Guardrail<EventSanitizeFn>>,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
) -> bool {
    native::dispatch_transformed_event(event, transform, sanitizers, subscribers, scope_stack)
}

/// Register a FIFO barrier for async work that will queue a subscriber event.
///
/// Dropping the returned publication handle releases the barrier, so error
/// paths cannot leave the dispatcher blocked.
pub(crate) fn register_async_publication() -> Option<native::AsyncPublication> {
    native::register_async_publication()
}

pub(crate) use native::{AsyncPublication, PendingPublication};

/// Register pending asynchronous work that must finish before a later
/// subscriber flush can complete.
///
/// Unlike an async publication barrier, this does not block unrelated
/// dispatcher delivery. Dropping the returned handle releases pending flushes
/// after previously queued terminal publications have been delivered.
pub(crate) fn register_pending_publication() -> Option<native::PendingPublication> {
    native::register_pending_publication()
}

/// Run asynchronous work as part of a registered pending publication and
/// release it when the work completes or is dropped. A flush issued by the
/// work waits for queued publications but not for unfinished terminal
/// publications, including this one.
pub(crate) async fn with_pending_publication<F: Future>(
    pending: Option<PendingPublication>,
    future: F,
) -> F::Output {
    native::with_pending_publication(pending, future).await
}

/// Run asynchronous middleware as part of an already-registered publication,
/// buffering the finalization publications explicitly assigned to its reserved
/// FIFO position.
///
/// Re-entrant subscriber flushes are no-ops in this context because the
/// publication's FIFO barrier cannot complete until the middleware returns.
pub(crate) async fn with_async_publication_context<F: Future>(
    publication: Option<native::AsyncPublication>,
    future: F,
) -> F::Output {
    native::with_async_publication_context(publication, future).await
}

/// Schedule detached stream-finalization publication on the process-local
/// executor. The executor uses one worker thread and is reset after fork.
pub(crate) fn spawn_background_publication<F>(future: F) -> bool
where
    F: Future<Output = ()> + Send + 'static,
{
    native::spawn_background_publication(future)
}

/// Wait for all queued subscriber callbacks and managed terminal publications
/// registered before this call, including publications emitted transitively by
/// those callbacks.
pub fn flush_subscribers() -> Result<()> {
    native::flush_subscribers()
}

/// Wait for subscriber completion and signal once the flush request has been
/// queued, immediately before waiting for the dispatcher to acknowledge it.
#[doc(hidden)]
pub fn flush_subscribers_with_started_signal(started: std::sync::mpsc::Sender<()>) -> Result<()> {
    native::flush_subscribers_with_started_signal(started)
}

/// Wait only for subscriber publications already queued on the dispatcher.
///
/// Plugin teardown uses this legacy barrier so it can detach registries while
/// managed callbacks from an earlier snapshot remain in flight.
pub(crate) fn flush_queued_subscribers() -> Result<()> {
    native::flush_queued_subscribers()
}

/// Acquire process-local dispatcher resources before a Unix `fork`.
#[doc(hidden)]
pub fn prepare_for_fork() {
    native::prepare_for_fork();
}

/// Release process-local dispatcher resources in the parent after a Unix `fork`.
#[doc(hidden)]
pub fn resume_after_fork_parent() {
    native::resume_after_fork_parent();
}

/// Reset and release inherited dispatcher resources in the child after a Unix `fork`.
#[doc(hidden)]
pub fn reset_after_fork_child() {
    native::reset_after_fork_child();
}

/// Return whether the current callback was invoked by queued event publication.
///
/// Bindings use this to make re-entrant flush operations non-blocking while
/// the serial dispatcher is awaiting middleware on another language runtime.
#[doc(hidden)]
#[must_use]
pub fn in_dispatcher_callback() -> bool {
    native::in_dispatcher_callback()
}
