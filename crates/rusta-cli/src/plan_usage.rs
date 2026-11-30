//! `/usage`'s account section: what the account behind the session's key has
//! left, read live when it is asked for.
//!
//! - **Kimi Code**: the plan's windows, from `GET {base}/usages` — five hours,
//!   and the week.
//! - **Z.AI's GLM Coding Plan**: the plan's windows, from
//!   `GET /api/monitor/usage/quota/limit` — tokens over five hours and the
//!   week, and the plan's MCP tool calls. A key with no plan of its own may be
//!   a team seat: the account's team project is then found with
//!   `GET /api/biz/customer/getCustomerInfo` and asked for with `type=2`.
//! - **DeepSeek** and **Kimi's platform**: the pay-per-token balance, from
//!   `GET {base}/user/balance` and `GET {base}/users/me/balance`.
//!
//! None of these costs a token. Any other endpoint has nothing to read.

use chrono::{DateTime, Local, TimeZone, Utc};
use reqwest::header::HeaderMap;
use serde::Deserialize;
use serde_json::Value;

/// How long a read may take before `/usage` answers without it.
const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// What the account has left.
#[derive(Debug, Clone, PartialEq)]
pub enum Account {
    /// A plan's usage windows.
    Plan { name: String, windows: Vec<Window> },
    /// A pay-per-token balance: each amount with its currency, and whether
    /// the account can make requests.
    Balance {
        name: String,
        amounts: Vec<String>,
        available: bool,
    },
    /// The account has none of these, or they could not be read: why.
    Unknown(String),
}

/// One of a plan's usage windows.
#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    /// What it counts, and over how long: `5-hour window`, `Weekly MCP calls`.
    pub label: String,
    /// How much of it is used, in percent.
    pub used_percent: f64,
    /// The counts behind the percentage, when the plan gives them.
    pub counts: Option<String>,
    /// When it starts over.
    pub resets_at: Option<DateTime<Utc>>,
}

/// Which account a session's endpoint bills.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    KimiCode,
    KimiPlatform,
    ZaiCodingPlan,
    DeepSeek,
}

impl Source {
    /// The account `provider`'s endpoint `base_url` bills, if one can be read.
    #[must_use]
    pub fn of(provider: &str, base_url: &str) -> Option<Self> {
        let url = url::Url::parse(base_url).ok()?;
        let host = url.host_str()?;
        match provider {
            "kimi" if host == "api.kimi.com" => Some(Self::KimiCode),
            "kimi" if host.ends_with("moonshot.ai") || host.ends_with("moonshot.cn") => {
                Some(Self::KimiPlatform)
            }
            "glm" if url.path().contains("/coding/") => Some(Self::ZaiCodingPlan),
            "deepseek" if host == "api.deepseek.com" => Some(Self::DeepSeek),
            _ => None,
        }
    }
}

/// Read what the account behind `key` has left, from `source`'s endpoint
/// `base_url`; `headers` are the session's custom headers.
pub async fn read(source: Source, base_url: &str, key: &str, headers: &HeaderMap) -> Account {
    let result = tokio::time::timeout(TIMEOUT, async {
        match source {
            Source::KimiCode => kimi_code(base_url, key, headers).await,
            Source::KimiPlatform => kimi_platform(base_url, key, headers).await,
            Source::ZaiCodingPlan => zai_coding_plan(base_url, key).await,
            Source::DeepSeek => deepseek(base_url, key, headers).await,
        }
    })
    .await;
    match result {
        Ok(Ok(account)) => account,
        Ok(Err(why)) => Account::Unknown(format!("could not be read: {why}")),
        Err(_) => Account::Unknown("could not be read in time".to_string()),
    }
}

/// The account section of `/usage`.
#[must_use]
pub fn render(account: &Account) -> String {
    match account {
        Account::Plan { name, windows } => {
            let width = windows
                .iter()
                .map(|w| w.label.chars().count())
                .max()
                .unwrap_or(0);
            let mut out = format!("Account ({name}):");
            for window in windows {
                out.push_str(&format!(
                    "\n  {:<width$}  {} used",
                    window.label,
                    percent(window.used_percent)
                ));
                if let Some(counts) = &window.counts {
                    out.push_str(&format!(" ({counts})"));
                }
                if let Some(at) = window.resets_at {
                    out.push_str(&format!(", starts over {}", when(at)));
                }
            }
            out
        }
        Account::Balance {
            name,
            amounts,
            available,
        } => {
            let amounts = if amounts.is_empty() {
                "no balance listed".to_string()
            } else {
                amounts.join(", ")
            };
            if *available {
                format!("Account ({name}): {amounts}.")
            } else {
                format!(
                    "Account ({name}): {amounts}. The account cannot make requests until it is \
                     topped up."
                )
            }
        }
        Account::Unknown(why) => format!("Account: {why}."),
    }
}

/// `value` percent, without a fraction when it has none to speak of.
fn percent(value: f64) -> String {
    if (value - value.round()).abs() < 0.05 {
        format!("{value:.0}%")
    } else {
        format!("{value:.1}%")
    }
}

/// When `at` is, in the local time: the time alone today, the weekday and
/// date otherwise.
fn when(at: DateTime<Utc>) -> String {
    let local = at.with_timezone(&Local);
    if local.date_naive() == Local::now().date_naive() {
        format!("at {}", local.format("%H:%M"))
    } else {
        format!("on {}", local.format("%a %-d %b %H:%M"))
    }
}

/// `GET url` with the headers given, its JSON body, or why there is none.
async fn get_json(url: &str, headers: HeaderMap) -> Result<Value, String> {
    let client = lm_bridge::http::client_builder()
        .timeout(TIMEOUT)
        .build()
        .map_err(|e| e.to_string())?;
    let response = client
        .get(url)
        .headers(headers)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = response.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        return Err("the API key was refused".to_string());
    }
    if !status.is_success() {
        return Err(format!("HTTP {status}"));
    }
    response
        .json()
        .await
        .map_err(|_| "the response is not JSON".to_string())
}

/// The session's custom headers with the key as a bearer token.
fn bearer(key: &str, headers: &HeaderMap) -> Result<HeaderMap, String> {
    let mut headers = headers.clone();
    let value = format!("Bearer {key}")
        .parse()
        .map_err(|_| "the API key is not a valid header value".to_string())?;
    headers.insert(reqwest::header::AUTHORIZATION, value);
    Ok(headers)
}

fn joined(base_url: &str, path: &str) -> String {
    format!("{}/{path}", base_url.trim_end_matches('/'))
}

/// A time given as RFC 3339 text.
fn rfc3339(value: &Value) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(value.as_str()?)
        .ok()
        .map(|at| at.with_timezone(&Utc))
}

/// A number given as a number or as text.
fn number(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
}

async fn kimi_code(base_url: &str, key: &str, headers: &HeaderMap) -> Result<Account, String> {
    let body = get_json(&joined(base_url, "usages"), bearer(key, headers)?).await?;
    let windows = kimi_code_windows(&body);
    if windows.is_empty() {
        return Err("the response is not the documented usage".to_string());
    }
    Ok(Account::Plan {
        name: "Kimi Code".to_string(),
        windows,
    })
}

/// Kimi Code's windows: `usages.limit_<n><h|d>`, each with the share used
/// and when it starts over; or, where a plan lists none, its total in
/// `usage`.
fn kimi_code_windows(body: &Value) -> Vec<Window> {
    let mut windows = Vec::new();
    if let Some(usages) = body.get("usages").and_then(Value::as_object) {
        let mut named: Vec<(u64, String, &Value)> = usages
            .iter()
            .filter_map(|(name, window)| {
                let span = name.strip_prefix("limit_")?;
                let (count, unit) = span.split_at(span.len().checked_sub(1)?);
                let count: u64 = count.parse().ok()?;
                let (hours, label) = match unit {
                    "h" => (count, format!("{count}-hour window")),
                    "d" if count == 7 => (count * 24, "Weekly window".to_string()),
                    "d" => (count * 24, format!("{count}-day window")),
                    _ => return None,
                };
                Some((hours, label, window))
            })
            .collect();
        named.sort_by_key(|(hours, _, _)| *hours);
        for (_, label, window) in named {
            let Some(ratio) = window.get("used_ratio").and_then(number) else {
                continue;
            };
            windows.push(Window {
                label,
                used_percent: ratio * 100.0,
                counts: None,
                resets_at: window.get("reset_time").and_then(rfc3339),
            });
        }
    }
    if windows.is_empty()
        && let Some(usage) = body.get("usage")
        && let (Some(limit), Some(used)) = (
            usage.get("limit").and_then(number),
            usage.get("used").and_then(number),
        )
        && limit > 0.0
    {
        windows.push(Window {
            label: "Plan total".to_string(),
            used_percent: used / limit * 100.0,
            counts: None,
            resets_at: usage.get("resetTime").and_then(rfc3339),
        });
    }
    windows
}

async fn kimi_platform(base_url: &str, key: &str, headers: &HeaderMap) -> Result<Account, String> {
    #[derive(Deserialize)]
    struct Body {
        data: Balances,
    }
    #[derive(Deserialize)]
    struct Balances {
        available_balance: f64,
        voucher_balance: f64,
        cash_balance: f64,
    }
    let body = get_json(&joined(base_url, "users/me/balance"), bearer(key, headers)?).await?;
    let Body { data } = serde_json::from_value(body)
        .map_err(|_| "the response is not the documented balance".to_string())?;
    // The international platform bills in US dollars, the mainland one in
    // yuan.
    let currency = if base_url.contains("moonshot.cn") {
        "CNY"
    } else {
        "USD"
    };
    Ok(Account::Balance {
        name: "Kimi platform".to_string(),
        amounts: vec![format!(
            "{:.2} {currency} available ({:.2} in vouchers, {:.2} in cash)",
            data.available_balance, data.voucher_balance, data.cash_balance
        )],
        available: data.available_balance > 0.0,
    })
}

/// DeepSeek's `GET /user/balance`: whether the account can make requests,
/// and what is left in each currency.
#[derive(Debug, Deserialize)]
pub struct DeepseekBalance {
    pub is_available: bool,
    #[serde(default)]
    pub balance_infos: Vec<DeepseekBalanceInfo>,
}

#[derive(Debug, Deserialize)]
pub struct DeepseekBalanceInfo {
    pub currency: String,
    pub total_balance: String,
}

impl DeepseekBalance {
    /// What is left, per currency: `20.56 USD`.
    #[must_use]
    pub fn amounts(&self) -> Vec<String> {
        self.balance_infos
            .iter()
            .map(|info| format!("{} {}", info.total_balance, info.currency))
            .collect()
    }
}

/// Read DeepSeek's balance from `base_url` with `key`.
pub async fn deepseek_balance(
    base_url: &str,
    key: &str,
    headers: &HeaderMap,
) -> Result<DeepseekBalance, String> {
    let body = get_json(&joined(base_url, "user/balance"), bearer(key, headers)?).await?;
    serde_json::from_value(body)
        .map_err(|_| "the response is not the documented balance".to_string())
}

async fn deepseek(base_url: &str, key: &str, headers: &HeaderMap) -> Result<Account, String> {
    let balance = deepseek_balance(base_url, key, headers).await?;
    Ok(Account::Balance {
        name: "DeepSeek".to_string(),
        amounts: balance.amounts(),
        available: balance.is_available,
    })
}

/// The headers Z.AI's account endpoints take: the bare key, without the
/// `Bearer` prefix, and for a team seat the organization and project.
fn zai_headers(key: &str, team: Option<&TeamProject>) -> Result<HeaderMap, String> {
    let invalid = |_| "the API key is not a valid header value".to_string();
    let mut headers = HeaderMap::new();
    headers.insert(
        reqwest::header::AUTHORIZATION,
        key.parse().map_err(invalid)?,
    );
    if let Some(team) = team {
        headers.insert(
            "bigmodel-organization",
            team.organization.parse().map_err(invalid)?,
        );
        headers.insert("bigmodel-project", team.project.parse().map_err(invalid)?);
    }
    Ok(headers)
}

/// A team project an account has a seat in.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TeamProject {
    organization: String,
    project: String,
}

/// Z.AI's project type for a team (seat) project; a personal one is `1`.
const TEAM_PROJECT_TYPE: i64 = 2;

async fn zai_coding_plan(base_url: &str, key: &str) -> Result<Account, String> {
    let url = url::Url::parse(base_url).map_err(|e| e.to_string())?;
    let origin = url.origin().ascii_serialization();
    let quota_url = format!("{origin}/api/monitor/usage/quota/limit");
    let body = get_json(&quota_url, zai_headers(key, None)?).await?;
    if zai_succeeded(&body) {
        return zai_plan("GLM Coding Plan", &body);
    }
    // No plan of its own: a team seat's quota is the team project's.
    let customer = get_json(
        &format!("{origin}/api/biz/customer/getCustomerInfo"),
        zai_headers(key, None)?,
    )
    .await?;
    let Some(team) = team_project(&customer) else {
        return Ok(Account::Unknown(
            "this key has no GLM Coding Plan, of its own or as a team seat".to_string(),
        ));
    };
    let body = get_json(
        &format!("{quota_url}?type=2"),
        zai_headers(key, Some(&team))?,
    )
    .await?;
    if !zai_succeeded(&body) {
        return Err(zai_failure(&body));
    }
    zai_plan("GLM Coding Plan, team seat", &body)
}

/// Whether a Z.AI answer reports success: `code` `0` or `200`, and no
/// `success: false`.
fn zai_succeeded(body: &Value) -> bool {
    let code_ok = match body.get("code") {
        None => true,
        Some(code) => number(code).is_some_and(|code| code == 0.0 || code == 200.0),
    };
    code_ok && body.get("success") != Some(&Value::Bool(false))
}

/// What a failed Z.AI answer says.
fn zai_failure(body: &Value) -> String {
    body.get("msg")
        .and_then(Value::as_str)
        .map_or_else(|| "Z.AI answered with an error".to_string(), str::to_string)
}

/// The first active team project an account's `getCustomerInfo` names.
fn team_project(customer: &Value) -> Option<TeamProject> {
    if !zai_succeeded(customer) {
        return None;
    }
    let organizations = customer.get("data")?.get("organizations")?.as_array()?;
    organizations.iter().find_map(|organization| {
        organization
            .get("projects")?
            .as_array()?
            .iter()
            .find_map(|project| {
                if project.get("projectType").and_then(Value::as_i64) != Some(TEAM_PROJECT_TYPE) {
                    return None;
                }
                if project
                    .get("status")
                    .and_then(Value::as_str)
                    .is_some_and(|status| !status.eq_ignore_ascii_case("active"))
                {
                    return None;
                }
                let id = |value: Option<&Value>| {
                    value
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|id| !id.is_empty())
                        .map(str::to_string)
                };
                Some(TeamProject {
                    organization: id(project.get("organizationId"))
                        .or_else(|| id(organization.get("organizationId")))?,
                    project: id(project.get("projectId"))?,
                })
            })
    })
}

/// A Z.AI quota answer as the plan's windows: `data.limits`, each a kind
/// (`TOKENS_LIMIT`, `CREDIT_LIMIT`, `TIME_LIMIT` for MCP calls), a span
/// (`unit` 3 hours, 4 days, 6 weeks, times `number`), the share used, the
/// counts, and when it starts over (`nextResetTime`, in milliseconds).
fn zai_plan(name: &str, body: &Value) -> Result<Account, String> {
    let data = body
        .get("data")
        .ok_or_else(|| "the response is not the documented quota".to_string())?;
    let name = match data.get("level").and_then(Value::as_str) {
        Some(level) if !level.is_empty() => format!("{name}, {}", level.to_lowercase()),
        _ => name.to_string(),
    };
    let windows: Vec<Window> = data
        .get("limits")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(zai_window)
        .collect();
    if windows.is_empty() {
        return Err("the response is not the documented quota".to_string());
    }
    Ok(Account::Plan { name, windows })
}

fn zai_window(row: &Value) -> Option<Window> {
    let kind = row.get("type").and_then(Value::as_str)?;
    let (what, counted) = match kind {
        "TOKENS_LIMIT" => ("tokens", None),
        "CREDIT_LIMIT" => ("credits", Some("credits")),
        "TIME_LIMIT" => ("MCP calls", Some("calls")),
        _ => return None,
    };
    let used = row.get("currentValue").and_then(number);
    let limit = row.get("usage").and_then(number);
    let used_percent = row
        .get("percentage")
        .and_then(number)
        .or(match (used, limit) {
            (Some(used), Some(limit)) if limit > 0.0 => Some(used / limit * 100.0),
            _ => None,
        })?;
    let count = row.get("number").and_then(Value::as_u64).unwrap_or(1);
    let span = match row.get("unit").and_then(Value::as_u64) {
        Some(3) => Some(format!("{count}-hour")),
        Some(4) if count == 1 => Some("Daily".to_string()),
        Some(4) => Some(format!("{count}-day")),
        Some(6) if count == 1 => Some("Weekly".to_string()),
        Some(6) => Some(format!("{count}-week")),
        _ => None,
    };
    let label = match span {
        Some(span) => format!("{span} {what}"),
        None => capitalized(what),
    };
    let counts = match (counted, used, limit) {
        (Some(unit), Some(used), Some(limit)) => Some(format!(
            "{} of {} {unit}",
            crate::context_view::thousands(used as u64),
            crate::context_view::thousands(limit as u64)
        )),
        _ => None,
    };
    let resets_at = row
        .get("nextResetTime")
        .and_then(Value::as_i64)
        .filter(|at| *at > 0)
        .and_then(|at| Utc.timestamp_millis_opt(at).single());
    Some(Window {
        label,
        used_percent: used_percent.min(100.0),
        counts,
        resets_at,
    })
}

fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(chars).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn each_endpoint_bills_its_own_account() {
        let of = Source::of;
        assert_eq!(
            of("kimi", "https://api.kimi.com/coding/v1"),
            Some(Source::KimiCode)
        );
        assert_eq!(
            of("kimi", "https://api.moonshot.ai/v1"),
            Some(Source::KimiPlatform)
        );
        assert_eq!(
            of("kimi", "https://api.moonshot.cn/v1"),
            Some(Source::KimiPlatform)
        );
        assert_eq!(
            of("glm", "https://api.z.ai/api/coding/paas/v4"),
            Some(Source::ZaiCodingPlan)
        );
        assert_eq!(of("glm", "https://api.z.ai/api/paas/v4"), None);
        assert_eq!(
            of("deepseek", "https://api.deepseek.com"),
            Some(Source::DeepSeek)
        );
        assert_eq!(of("deepseek", "http://localhost:8080/v1"), None);
        assert_eq!(of("openai", "https://api.openai.com/v1"), None);
    }

    /// Kimi Code's windows, as `GET /usages` answered on 2026-11-30.
    #[test]
    fn kimi_codes_windows_are_read_shortest_first() {
        let body = json!({
            "usage": {"limit": "100", "used": "50", "remaining": "50",
                      "resetTime": "2026-12-02T06:15:15.202463Z"},
            "usages": {
                "limit_7d": {"used_ratio": 0.5043, "reset_time": "2026-12-02T06:15:14Z"},
                "limit_5h": {"used_ratio": 0, "reset_time": "2026-11-30T10:15:14Z"}
            }
        });
        let windows = kimi_code_windows(&body);
        let labels: Vec<&str> = windows.iter().map(|w| w.label.as_str()).collect();
        assert_eq!(labels, ["5-hour window", "Weekly window"]);
        assert!((windows[1].used_percent - 50.43).abs() < 1e-9);
        assert_eq!(
            windows[0].resets_at,
            Some(Utc.with_ymd_and_hms(2026, 11, 30, 10, 15, 14).unwrap())
        );

        let total_only = json!({"usage": {"limit": "100", "used": "25"}});
        assert_eq!(kimi_code_windows(&total_only)[0].label, "Plan total");
        assert!(kimi_code_windows(&json!({})).is_empty());
    }

    #[test]
    fn zai_quota_rows_read_as_the_plans_windows() {
        let body = json!({
            "code": 200, "success": true,
            "data": {"level": "PRO", "limits": [
                {"type": "TOKENS_LIMIT", "unit": 3, "number": 5, "percentage": 12,
                 "nextResetTime": 1_796_000_000_000_i64},
                {"type": "TOKENS_LIMIT", "unit": 6, "number": 1, "percentage": 40.5},
                {"type": "TIME_LIMIT", "unit": 5, "number": 1, "currentValue": 35, "usage": 1000},
                {"type": "SOMETHING_NEW", "percentage": 1}
            ]}
        });
        assert!(zai_succeeded(&body));
        let Ok(Account::Plan { name, windows }) = zai_plan("GLM Coding Plan", &body) else {
            panic!("a plan");
        };
        assert_eq!(name, "GLM Coding Plan, pro");
        let labels: Vec<&str> = windows.iter().map(|w| w.label.as_str()).collect();
        assert_eq!(labels, ["5-hour tokens", "Weekly tokens", "MCP calls"]);
        assert_eq!(windows[2].counts.as_deref(), Some("35 of 1,000 calls"));
        assert!((windows[2].used_percent - 3.5).abs() < 1e-9);
        assert!(windows[0].resets_at.is_some());
    }

    /// A key without a plan of its own answers with a business error; the
    /// account's active team project is the one a team seat's quota is
    /// asked for.
    #[test]
    fn a_team_seat_is_found_among_the_accounts_projects() {
        let no_plan = json!({"code": 500, "msg": "no coding plan", "success": false});
        assert!(!zai_succeeded(&no_plan));
        assert_eq!(zai_failure(&no_plan), "no coding plan");

        let customer = json!({"code": 200, "data": {"organizations": [
            {"organizationId": "org-1", "projects": [
                {"projectId": "p-personal", "projectType": 1, "status": "active"},
                {"projectId": "p-old", "projectType": 2, "status": "disabled"},
                {"projectId": "p-team", "projectType": 2, "status": "ACTIVE"}
            ]}
        ]}});
        assert_eq!(
            team_project(&customer),
            Some(TeamProject {
                organization: "org-1".to_string(),
                project: "p-team".to_string()
            })
        );
        let personal = json!({"code": 200, "data": {"organizations": [
            {"organizationId": "org-1", "projects": [{"projectId": "p", "projectType": 1}]}
        ]}});
        assert_eq!(team_project(&personal), None);
    }

    #[test]
    fn the_account_section_reads_plainly() {
        let plan = Account::Plan {
            name: "GLM Coding Plan, pro".to_string(),
            windows: vec![
                Window {
                    label: "5-hour tokens".to_string(),
                    used_percent: 12.0,
                    counts: None,
                    resets_at: None,
                },
                Window {
                    label: "MCP calls".to_string(),
                    used_percent: 3.5,
                    counts: Some("35 of 1,000 calls".to_string()),
                    resets_at: None,
                },
            ],
        };
        assert_eq!(
            render(&plan),
            "Account (GLM Coding Plan, pro):\n  5-hour tokens  12% used\n  MCP calls      3.5% used (35 of 1,000 calls)"
        );
        let spent = Account::Balance {
            name: "DeepSeek".to_string(),
            amounts: vec!["0.00 USD".to_string()],
            available: false,
        };
        assert!(render(&spent).starts_with("Account (DeepSeek): 0.00 USD. The account cannot"));
        assert_eq!(
            render(&Account::Unknown("could not be read: HTTP 503".to_string())),
            "Account: could not be read: HTTP 503."
        );
    }
}
