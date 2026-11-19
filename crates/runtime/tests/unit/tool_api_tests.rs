// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for tool API lifecycle behavior.

#![allow(clippy::await_holding_lock)]

use std::sync::{Arc, Mutex};

use serde_json::json;

use super::{ToolCallExecuteParams, tool_call_execute};
use crate::api::event::ScopeCategory;
use crate::api::runtime::{NemoRelayContextState, global_context};
use crate::api::subscriber::{deregister_subscriber, flush_subscribers, register_subscriber};
use crate::error::FlowError;
use crate::json::Json;

fn reset_global() {
    crate::shared_runtime::reset_runtime_owner_for_tests();
    let context = global_context();
    *context.write().unwrap() = NemoRelayContextState::new();
}

fn lock_global_runtime() -> std::sync::MutexGuard<'static, ()> {
    crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
}

#[test]
fn tool_call_execute_adds_otel_status_metadata_to_end_events() {
    let _guard = lock_global_runtime();
    reset_global();

    let captured_events = Arc::new(Mutex::new(Vec::<(String, Option<Json>)>::new()));
    let subscriber_events = captured_events.clone();
    register_subscriber(
        "tool-status-metadata",
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                subscriber_events
                    .lock()
                    .unwrap()
                    .push((event.name().to_string(), event.metadata().cloned()));
            }
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let result = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("tool-ok")
                .args(json!({"value": 1}))
                .func(Arc::new(|_args| {
                    Box::pin(async { Ok(json!({"ok": true}).into()) })
                }))
                .metadata(json!({"caller": "tool-ok", "otel.status_code": "USER"}))
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(result.result, json!({"ok": true}));
        assert!(result.annotation.is_none());

        // A handled tool failure is returned normally, but its span is an error.
        let handled = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("tool-handled-error")
                .args(json!({}))
                .func(Arc::new(|_args| {
                    Box::pin(async {
                        Ok(json!({
                            "schema": "nemo.relay.tool_result@1",
                            "content": "handled failure",
                            "is_error": true,
                            "result": {"native": "preserved"}
                        })
                        .into())
                    })
                }))
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(handled.result["result"]["native"], json!("preserved"));

        let error = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("tool-error")
                .args(json!({"value": 2}))
                .func(Arc::new(|_args| {
                    Box::pin(async { Err(FlowError::Internal("tool boom".to_string())) })
                }))
                .metadata(json!({"caller": "tool-error"}))
                .build(),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("tool boom"));
    });

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("tool-status-metadata").unwrap());

    let events = captured_events.lock().unwrap();
    let metadata_for = |name: &str| {
        events
            .iter()
            .find(|event| event.0 == name)
            .and_then(|event| event.1.as_ref())
            .unwrap_or_else(|| panic!("missing end event metadata for {name}"))
    };

    let success_metadata = metadata_for("tool-ok");
    assert_eq!(success_metadata["caller"], json!("tool-ok"));
    assert_eq!(success_metadata["otel.status_code"], json!("OK"));
    assert!(success_metadata.get("otel.status_description").is_none());

    let handled_metadata = metadata_for("tool-handled-error");
    assert_eq!(handled_metadata["otel.status_code"], json!("ERROR"));
    assert!(handled_metadata.get("error.type").is_none());

    let error_metadata = metadata_for("tool-error");
    assert_eq!(error_metadata["caller"], json!("tool-error"));
    assert_eq!(error_metadata["otel.status_code"], json!("ERROR"));
    assert_eq!(error_metadata["error.type"], json!("internal_error"));
    assert!(
        error_metadata["otel.status_description"]
            .as_str()
            .unwrap()
            .contains("tool boom")
    );
}

/// Check stage order, result annotations, and lifecycle events for all tool option combinations.
#[test]
fn execution_options_select_stages_and_preserve_results_and_lifecycle() {
    use crate::api::execution::ExecutionOptions;
    use crate::api::registry::{
        register_tool_conditional_execution_guardrail, register_tool_execution_intercept,
        register_tool_request_intercept,
    };
    use crate::api::tool::ToolExecutionResult;

    let _guard = lock_global_runtime();
    reset_global();
    let stages = Arc::new(Mutex::new(Vec::new()));
    let seen = stages.clone();
    register_tool_conditional_execution_guardrail(
        "options-check",
        0,
        Arc::new(move |_, args| {
            let seen = seen.clone();
            Box::pin(async move {
                assert_eq!(args, json!({"original": true}));
                seen.lock().unwrap().push("conditional");
                Ok(None)
            })
        }),
    )
    .unwrap();
    let seen = stages.clone();
    register_tool_request_intercept(
        "options-request",
        0,
        false,
        Arc::new(move |_, _| {
            let seen = seen.clone();
            Box::pin(async move {
                seen.lock().unwrap().push("request");
                Ok(json!({"rewritten": true}))
            })
        }),
    )
    .unwrap();
    let seen = stages.clone();
    register_tool_execution_intercept(
        "options-execution",
        0,
        Arc::new(move |context, next| {
            let seen = seen.clone();
            Box::pin(async move {
                seen.lock().unwrap().push("execution");
                Ok(next(context.args().clone()).await?.into())
            })
        }),
    )
    .unwrap();
    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = events.clone();
    register_subscriber(
        "options-events",
        Arc::new(move |event| {
            if event.name() == "options-tool" {
                captured.lock().unwrap().push(event.scope_category());
            }
        }),
    )
    .unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        for mask in 0..8 {
            let options = ExecutionOptions {
                conditional_execution: mask & 1 == 0,
                request_intercepts: mask & 2 == 0,
                execution_intercepts: mask & 4 == 0,
            };
            stages.lock().unwrap().clear();
            events.lock().unwrap().clear();
            let seen = stages.clone();
            let result = tool_call_execute(
                ToolCallExecuteParams::builder()
                    .name("options-tool")
                    .args(json!({"original": true}))
                    .execution_options(options)
                    .func(Arc::new(move |args| {
                        let seen = seen.clone();
                        Box::pin(async move {
                            tokio::task::yield_now().await;
                            seen.lock().unwrap().push("callback");
                            Ok(ToolExecutionResult::new(args)
                                .with_annotation(json!({"opaque": true})))
                        })
                    }))
                    .build(),
            )
            .await
            .unwrap();
            assert_eq!(
                result.result,
                if options.request_intercepts {
                    json!({"rewritten": true})
                } else {
                    json!({"original": true})
                }
            );
            assert_eq!(result.annotation, Some(json!({"opaque": true})));
            let mut expected = vec![];
            if options.conditional_execution {
                expected.push("conditional");
            }
            if options.request_intercepts {
                expected.push("request");
            }
            if options.execution_intercepts {
                expected.push("execution");
            }
            expected.push("callback");
            assert_eq!(*stages.lock().unwrap(), expected);
            flush_subscribers().unwrap();
            assert_eq!(
                *events.lock().unwrap(),
                vec![Some(ScopeCategory::Start), Some(ScopeCategory::End)]
            );
        }
    });
    reset_global();
}

#[test]
fn execution_intercept_sees_the_session_of_the_enclosing_agent_scope() {
    use crate::api::registry::register_tool_execution_intercept;
    use crate::api::scope::{PopScopeParams, PushScopeParams, ScopeType, pop_scope, push_scope};
    use crate::api::tool::ToolExecutionResult;

    let _guard = lock_global_runtime();
    reset_global();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let captured = seen.clone();
    register_tool_execution_intercept(
        "session-probe",
        0,
        Arc::new(move |context, next| {
            let captured = captured.clone();
            Box::pin(async move {
                captured.lock().unwrap().push((
                    context.tool_call_id().map(str::to_string),
                    context.session_id().map(str::to_string),
                ));
                Ok(next(context.args().clone()).await?.into())
            })
        }),
    )
    .unwrap();
    let run = |call_id: &str| {
        let params = ToolCallExecuteParams::builder()
            .name("lookup")
            .args(json!({}))
            .tool_call_id_opt(Some(call_id.to_string()))
            .func(Arc::new(|_| {
                Box::pin(async { Ok(ToolExecutionResult::new(json!({}))) })
            }))
            .build();
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(tool_call_execute(params))
            .unwrap();
    };

    run("outside");
    let agent = push_scope(
        PushScopeParams::builder()
            .name("agent-name")
            .scope_type(ScopeType::Agent)
            .metadata(json!({"session_id": "session-1"}))
            .build(),
    )
    .unwrap();
    run("first");
    run("second");
    pop_scope(PopScopeParams::builder().handle_uuid(&agent.uuid).build()).unwrap();

    assert_eq!(
        *seen.lock().unwrap(),
        vec![
            (Some("outside".to_string()), None),
            (Some("first".to_string()), Some("session-1".to_string())),
            (Some("second".to_string()), Some("session-1".to_string())),
        ]
    );
    reset_global();
}

#[test]
fn required_tool_checks_refuse_when_a_captured_check_is_gone() {
    use super::{bind_required_tool_checks, tool_conditional_execution_required};
    use crate::api::registry::{
        RuntimeRegistrationKind, deregister_tool_conditional_execution_guardrail,
        register_tool_conditional_execution_guardrail, registration_identity,
    };

    const PLUGIN_CHECK: &str = "nemo-relay-plugin.v1.required-check-test:1:check";
    let _guard = lock_global_runtime();
    reset_global();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let captured = seen.clone();
    register_tool_conditional_execution_guardrail(
        PLUGIN_CHECK,
        0,
        Arc::new(move |_, args| {
            let captured = captured.clone();
            Box::pin(async move {
                captured.lock().unwrap().push(args);
                Ok(None)
            })
        }),
    )
    .unwrap();
    let identity = registration_identity(
        RuntimeRegistrationKind::ToolConditionalExecutionGuardrail,
        PLUGIN_CHECK,
    );
    let required = bind_required_tool_checks(std::slice::from_ref(&identity)).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        tool_conditional_execution_required("lookup", &json!({"q": 1}), &required)
            .await
            .unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![json!({"q": 1})]);

        deregister_tool_conditional_execution_guardrail(PLUGIN_CHECK).unwrap();
        let error = tool_conditional_execution_required("lookup", &json!({"q": 2}), &required)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("required tool check"));
        assert_eq!(seen.lock().unwrap().len(), 1);
    });

    // A registration that no plugin owns cannot be bound as required.
    register_tool_conditional_execution_guardrail(
        "global-check",
        0,
        Arc::new(|_, _| Box::pin(async { Ok(None) })),
    )
    .unwrap();
    let global = registration_identity(
        RuntimeRegistrationKind::ToolConditionalExecutionGuardrail,
        "global-check",
    );
    assert!(bind_required_tool_checks(&[global]).is_err());
    reset_global();
}
