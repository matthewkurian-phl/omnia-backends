//! Progress events beside a completion, read through
//! `Request::complete_observed`.
//!
//! Each operator argument is one event the guest expects, in order, and no
//! argument expects none:
//!
//! - `text:<text>` and `thinking:<summary>`;
//! - `host-tool:<name> <arguments> ok|err <output>`;
//! - `usage:<input>/<output>`, the tokens spent so far.
//!
//! The request lends the scenario's workspace and declares `lookup`, which
//! answers `42`.

#![cfg(target_arch = "wasm32")]

use std::future::ready;

use omnia_sdk::model::{Progress, Request, ToolCall};
use test_programs::{arguments, lend, lookup, user};

omnia_sdk::command::export!(scenario);

async fn scenario() {
    let expected = arguments();
    let request = Request::builder()
        .messages(vec![user("hi")])
        .maybe_workspace(lend())
        .tools(vec![lookup()])
        .build();
    let mut events = Vec::new();
    request
        .complete_observed(
            |_call: ToolCall| ready(Ok::<_, String>("42".to_owned())),
            |event| {
                events.push(describe(&event));
                ready(())
            },
        )
        .await
        .expect("the completion runs")
        .expect("the model answers");
    assert_eq!(events, expected);
}

fn describe(event: &Progress) -> String {
    match event {
        Progress::Text(text) => format!("text:{text}"),
        Progress::Thinking(summary) => format!("thinking:{summary}"),
        Progress::HostTool(tool) => {
            let (kind, output) = match &tool.output {
                Ok(output) => ("ok", output),
                Err(failure) => ("err", failure),
            };
            format!("host-tool:{} {} {kind} {output}", tool.name, tool.arguments)
        }
        Progress::Usage(usage) => format!("usage:{}/{}", usage.input_tokens, usage.output_tokens),
    }
}
