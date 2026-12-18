//! Conversation types shared by the session loop and the LLM engines.
//!
//! These live in their own module so that engines do not depend on the
//! session layer. `session` re-exports both, so existing imports such as
//! `voicekit_core::session::{Role, Turn}` keep working.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct Turn {
    pub role: Role,
    pub content: String,
}

impl Turn {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
        }
    }
}
