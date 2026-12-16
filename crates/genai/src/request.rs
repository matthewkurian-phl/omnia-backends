//! Translates a validated [`Request`] into the [`PreparedRequest`] a conversation opens with.

use anyhow::{Result, bail};
use genai::adapter::AdapterKind;
use genai::chat::{
    CacheControl, ChatMessage, ChatOptions, ChatRequest, ChatResponseFormat, JsonSpec,
    ReasoningEffort, Tool,
};
use jsonschema::Validator;
use omnia_sandbox::Access;
use omnia_wasi_model::{Effort, Error, Format, Request, Role, Tool as ModelTool};
use serde_json::Value;

use crate::tools::{SHELL_TOOL, workspace_tools};

#[derive(Debug)]
pub struct PreparedRequest {
    pub model: String,
    pub chat: ChatRequest,
    pub options: ChatOptions,
    pub format: Format,
    pub validator: Option<Validator>,
    pub check: bool,
    pub prompt_bytes: u64,
    // The prompt-cache breakpoint each round marks, for a provider that caches
    // a prompt only up to an explicit `cache_control` (Anthropic).
    pub breakpoint: Option<CacheControl>,
}

impl PreparedRequest {
    // A fault in the request is `Error::Invalid`: a reserved tool, a schema
    // that is not JSON or not a JSON Schema, or an effort genai does not know.
    pub fn translate(
        request: &Request, model: &str, max_tokens: u32, access: Access,
    ) -> Result<Self> {
        let (response_format, validator) = translate_format(&request.format)?;
        Ok(Self {
            model: model.to_owned(),
            chat: chat_request(request, access)?,
            options: chat_options(request, max_tokens, response_format)?,
            format: request.format.clone(),
            validator,
            check: request.check,
            prompt_bytes: prompt_bytes(request),
            breakpoint: AdapterKind::from_model(model)
                .is_ok_and(|kind| kind == AdapterKind::Anthropic)
                .then_some(CacheControl::Ephemeral),
        })
    }

    // The names of every tool the chat advertises, the workspace's included.
    pub fn declared(&self) -> Vec<String> {
        self.chat
            .tools
            .as_ref()
            .map_or_default(|tools| tools.iter().map(|tool| tool.name.to_string()).collect())
    }
}

// The provider's response format and the validator the same schema builds,
// parsed once.
fn translate_format(format: &Format) -> Result<(Option<ChatResponseFormat>, Option<Validator>)> {
    let spec = match format {
        Format::Text => return Ok((None, None)),
        Format::Json => return Ok((Some(ChatResponseFormat::JsonMode), None)),
        Format::Schema(spec) => spec,
    };
    let schema: Value = serde_json::from_str(&spec.schema)
        .map_err(|error| Error::Invalid(format!("format schema is not valid JSON: {error}")))?;
    let validator = jsonschema::validator_for(&schema).map_err(|error| {
        Error::Invalid(format!("format schema `{}` is not a valid JSON Schema: {error}", spec.name))
    })?;
    let json_spec = JsonSpec::new(spec.name.clone(), schema);
    Ok((Some(ChatResponseFormat::JsonSpec(json_spec)), Some(validator)))
}

fn chat_request(request: &Request, access: Access) -> Result<ChatRequest> {
    // map messages and system prompt
    let messages = request
        .messages
        .iter()
        .map(|m| match m.role {
            Role::System => ChatMessage::system(m.content.clone()),
            Role::Assistant => ChatMessage::assistant(m.content.clone()),
            Role::User => ChatMessage::user(m.content.clone()),
        })
        .collect();

    let mut chat = ChatRequest::new(messages);
    if let Some(system) = &request.system {
        chat = chat.with_system(system.clone());
    }

    // the declared tools first, then the workspace's
    let mut tools: Vec<Tool> = Vec::new();
    for tool in &request.tools {
        if tool.name == SHELL_TOOL {
            bail!(Error::Invalid(format!("tool `{SHELL_TOOL}` is reserved by the backend")));
        }
        tools.push(function_tool(tool)?);
    }
    tools.extend(workspace_tools(access));
    if !tools.is_empty() {
        chat = chat.with_tools(tools);
    }

    Ok(chat)
}

fn function_tool(declared: &ModelTool) -> Result<Tool> {
    let schema: Value = serde_json::from_str(&declared.input_schema).map_err(|error| {
        Error::Invalid(format!(
            "function tool `{}` input-schema is not valid JSON: {error}",
            declared.name
        ))
    })?;
    let mut tool = Tool::new(declared.name.clone()).with_schema(schema);
    tool.description.clone_from(&declared.description);
    Ok(tool)
}

fn chat_options(
    request: &Request, max_tokens: u32, response_format: Option<ChatResponseFormat>,
) -> Result<ChatOptions> {
    let mut options = ChatOptions::default().with_capture_usage(true);
    if let Some(response_format) = response_format {
        options = options.with_response_format(response_format);
    }

    // generation parameters
    let generation = request.generation.as_ref();
    options = options.with_max_tokens(
        generation.and_then(|generation| generation.max_tokens).unwrap_or(max_tokens),
    );

    if let Some(generation) = generation {
        if let Some(temperature) = generation.temperature {
            options = options.with_temperature(f64::from(temperature));
        }
        if let Some(top_p) = generation.top_p {
            options = options.with_top_p(f64::from(top_p));
        }
        if !generation.stop_sequences.is_empty() {
            options = options.with_stop_sequences(generation.stop_sequences.clone());
        }
        if let Some(seed) = generation.seed {
            options = options.with_seed(seed);
        }
        if let Some(effort) = &generation.effort {
            options = options.with_reasoning_effort(reasoning_effort(effort)?);
        }
    }

    Ok(options)
}

// A level by genai's own name, such as `minimal` or `xhigh`, passes through.
fn reasoning_effort(effort: &Effort) -> Result<ReasoningEffort, Error> {
    let level = effort.as_str();
    ReasoningEffort::from_keyword(level)
        .ok_or_else(|| Error::Invalid(format!("genai has no reasoning effort `{level}`")))
}

/// Marks a round's two prompt-cache breakpoints.
///
/// The first ends the static prefix, tools then system, so a later
/// completion with the same prefix reads it. It goes on the system prompt,
/// or on the last tool when there is no system prompt. The second is on the
/// newest message, so the next round of this conversation reads everything
/// before it. Earlier rounds' markers are not kept, so the request stays
/// within Anthropic's four breakpoints.
pub fn with_breakpoints(mut chat: ChatRequest, mark: &CacheControl) -> ChatRequest {
    if let Some(system) = chat.system.take() {
        let system = ChatMessage::system(system).with_options(mark.clone());
        chat.messages.insert(0, system);
    } else if let Some(tool) = chat.tools.as_mut().and_then(|tools| tools.last_mut()) {
        tool.cache_control = Some(mark.clone());
    }
    if let Some(newest) = chat.messages.pop() {
        chat.messages.push(newest.with_options(mark.clone()));
    }
    chat
}

fn prompt_bytes(request: &Request) -> u64 {
    let bytes = request.system.as_deref().map_or(0, str::len)
        + request.messages.iter().map(|message| message.content.len()).sum::<usize>();
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use genai::chat::{CacheControl, ChatMessage, ChatRequest, ChatRole, Tool};

    use super::with_breakpoints;

    fn marked(message: &ChatMessage) -> bool {
        message.options.as_ref().and_then(|options| options.cache_control.as_ref())
            == Some(&CacheControl::Ephemeral)
    }

    #[test]
    fn system_and_newest_message_are_marked() {
        let chat = ChatRequest::new(vec![
            ChatMessage::user("incident"),
            ChatMessage::assistant("candidate"),
            ChatMessage::user("correction"),
        ])
        .with_system("skill")
        .with_tools(vec![Tool::new("kb-search"), Tool::new("customer-incidents")]);

        let chat = with_breakpoints(chat, &CacheControl::Ephemeral);
        assert!(chat.system.is_none(), "the system prompt moves into a marked message");
        let roles: Vec<_> = chat.messages.iter().map(|message| message.role.clone()).collect();
        assert_eq!(roles, [ChatRole::System, ChatRole::User, ChatRole::Assistant, ChatRole::User]);
        let marks: Vec<_> = chat.messages.iter().map(marked).collect();
        assert_eq!(marks, [true, false, false, true]);
        let tools = chat.tools.expect("tools");
        assert!(
            tools.iter().all(|tool| tool.cache_control.is_none()),
            "the system mark covers them"
        );
    }

    #[test]
    fn last_tool_is_marked_without_a_system_prompt() {
        let chat = ChatRequest::new(vec![ChatMessage::user("incident")])
            .with_tools(vec![Tool::new("kb-search"), Tool::new("customer-incidents")]);

        let chat = with_breakpoints(chat, &CacheControl::Ephemeral);
        let tools = chat.tools.expect("tools");
        assert!(tools[0].cache_control.is_none());
        assert_eq!(tools[1].cache_control, Some(CacheControl::Ephemeral));
        assert!(marked(&chat.messages[0]));
    }

    #[test]
    fn only_the_newest_round_keeps_its_mark() {
        let first = with_breakpoints(
            ChatRequest::new(vec![ChatMessage::user("incident")]).with_system("skill"),
            &CacheControl::Ephemeral,
        );
        assert!(marked(&first.messages[1]));
        // the conversation keeps its unmarked chat; each round marks a fresh clone
        let next = ChatRequest::new(vec![ChatMessage::user("incident"), ChatMessage::user("more")])
            .with_system("skill");
        let next = with_breakpoints(next, &CacheControl::Ephemeral);
        let marks: Vec<_> = next.messages.iter().map(marked).collect();
        assert_eq!(marks, [true, false, true]);
    }
}
