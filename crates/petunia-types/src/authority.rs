// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AuthorityError {
    #[error("unknown authority: {0}")]
    UnknownAuthority(String),
    #[error("unknown authority rank: {0}")]
    UnknownRank(i16),
    #[error("admin authority required (found {0})")]
    AdminRequired(String),
}

/// Authoritative role rank stored explicitly as SMALLINT in Postgres.
/// Never rely on lexical text ordering (alphabetically "admin" < "employee").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Authority {
    Employee,
    Executive,
    Admin,
}

impl Authority {
    pub const EMPLOYEE_RANK: i16 = 10;
    pub const EXECUTIVE_RANK: i16 = 20;
    pub const ADMIN_RANK: i16 = 30;

    pub const fn rank(self) -> i16 {
        match self {
            Self::Employee => Self::EMPLOYEE_RANK,
            Self::Executive => Self::EXECUTIVE_RANK,
            Self::Admin => Self::ADMIN_RANK,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Employee => "employee",
            Self::Executive => "executive",
            Self::Admin => "admin",
        }
    }

    pub fn parse(s: &str) -> Result<Self, AuthorityError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "employee" => Ok(Self::Employee),
            "executive" => Ok(Self::Executive),
            "admin" => Ok(Self::Admin),
            other => Err(AuthorityError::UnknownAuthority(other.to_string())),
        }
    }

    pub fn from_rank(rank: i16) -> Result<Self, AuthorityError> {
        match rank {
            Self::EMPLOYEE_RANK => Ok(Self::Employee),
            Self::EXECUTIVE_RANK => Ok(Self::Executive),
            Self::ADMIN_RANK => Ok(Self::Admin),
            other => Err(AuthorityError::UnknownRank(other)),
        }
    }

    pub fn satisfies(self, min_required: Authority) -> bool {
        self.rank() >= min_required.rank()
    }
}

impl PartialOrd for Authority {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Authority {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank().cmp(&other.rank())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserStatus {
    Active,
    Disabled,
}

impl UserStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Disabled => "disabled",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "active" => Some(Self::Active),
            "disabled" => Some(Self::Disabled),
            _ => None,
        }
    }
}

/// Typed storage-boundary scope enforcing user isolation on every user-owned query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserScope {
    email: String,
    authority: Authority,
}

impl UserScope {
    pub fn new(email: impl AsRef<str>, authority: Authority) -> Self {
        Self {
            email: crate::security::normalize_email(email.as_ref()),
            authority,
        }
    }

    pub fn email(&self) -> &str {
        &self.email
    }

    pub fn authority(&self) -> Authority {
        self.authority
    }
}

/// Explicit privileged capability marker required for cross-user governance/audit queries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdminScope {
    email: String,
}

impl AdminScope {
    pub fn try_new(email: impl AsRef<str>, authority: Authority) -> Result<Self, AuthorityError> {
        if authority != Authority::Admin {
            return Err(AuthorityError::AdminRequired(authority.as_str().to_string()));
        }
        Ok(Self {
            email: crate::security::normalize_email(email.as_ref()),
        })
    }

    pub fn email(&self) -> &str {
        &self.email
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunKind {
    Primary,
    Subagent,
}

impl RunKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Primary => "primary",
            Self::Subagent => "subagent",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
    WaitingConfirmation,
    ReconciliationRequired,
}

impl RunStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::WaitingConfirmation => "waiting_confirmation",
            Self::ReconciliationRequired => "reconciliation_required",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "queued" => Some(Self::Queued),
            "running" => Some(Self::Running),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            "cancelled" => Some(Self::Cancelled),
            "waiting_confirmation" => Some(Self::WaitingConfirmation),
            "reconciliation_required" => Some(Self::ReconciliationRequired),
            _ => None,
        }
    }

    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Cancelled | Self::ReconciliationRequired
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestStatus {
    Queued,
    Running,
    Completed,
    Partial,
    Blocked,
    Failed,
    Cancelled,
    WaitingConfirmation,
    ReconciliationRequired,
    Unauthorized,
    Ignored,
}

impl RequestStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Partial => "partial",
            Self::Blocked => "blocked",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::WaitingConfirmation => "waiting_confirmation",
            Self::ReconciliationRequired => "reconciliation_required",
            Self::Unauthorized => "unauthorized",
            Self::Ignored => "ignored",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalType {
    Steer,
    Cancel,
}

impl SignalType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Steer => "steer",
            Self::Cancel => "cancel",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "steer" => Some(Self::Steer),
            "cancel" => Some(Self::Cancel),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectClass {
    Read,
    Write,
    Irreversible,
    FinalReply,
}

impl EffectClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Irreversible => "irreversible",
            Self::FinalReply => "final_reply",
        }
    }

    pub const fn is_mutating(self) -> bool {
        !matches!(self, Self::Read)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OwnershipMode {
    Engine,
    BrokerPassthrough,
}

impl OwnershipMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Engine => "engine",
            Self::BrokerPassthrough => "broker_passthrough",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authority_ordering_is_numeric_not_lexical() {
        assert!(Authority::Admin > Authority::Executive);
        assert!(Authority::Executive > Authority::Employee);
        assert!(Authority::Admin.satisfies(Authority::Employee));
        assert!(Authority::Admin.satisfies(Authority::Executive));
        assert!(!Authority::Employee.satisfies(Authority::Executive));
        assert!(!Authority::Executive.satisfies(Authority::Admin));
    }
}
