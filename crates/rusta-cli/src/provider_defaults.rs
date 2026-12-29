//! Single source of truth for provider names, model resolution, and defaults.
//!
//! The provider a session builds and the one `doctor` reports on both read from
//! here, so `doctor` approves no provider the session would refuse, and finds the
//! model wherever the session would (`KIMI_MODEL_NAME` included).

use crate::endpoints::Billing;

/// Providers the runtime can actually construct.
///
/// Must stay in sync with the dispatch in [`crate::provider_setup::build_provider_for`]; the
/// `providers_match_dispatch` test below enforces that.
pub const VALID_PROVIDERS: &[&str] = &["kimi", "glm", "zai", "openai", "deepseek"];

/// Provider used when none is given on the CLI, in config, or in the environment.
pub const DEFAULT_PROVIDER: &str = "kimi";

/// A context window of `n` tokens as vendors write it: `1M`, `256K`, `128K`.
///
/// Vendors mix binary windows (262,144 is "256K") with decimal ones (128,000
/// is "128K"), so a round decimal count reads as decimal and only then is the
/// binary unit tried.
#[must_use]
pub fn format_window(n: u64) -> String {
    const MI: u64 = 1_048_576;
    match n {
        0 => "0".to_string(),
        n if n % MI == 0 => format!("{}M", n / MI),
        n if n % 1_000_000 == 0 => format!("{}M", n / 1_000_000),
        n if n % 1_000 == 0 => format!("{}K", n / 1_000),
        n if n % 1_024 == 0 => format!("{}K", n / 1_024),
        n => format!("{}K", (n + 500) / 1_000),
    }
}

/// The environment variable consulted for `provider`'s model, if any.
#[must_use]
pub fn model_env_var(provider: &str) -> Option<&'static str> {
    match provider {
        "kimi" => Some("KIMI_MODEL_NAME"),
        "glm" | "zai" => Some("ZAI_MODEL_NAME"),
        "openai" => Some("OPENAI_MODEL_NAME"),
        "deepseek" => Some("DEEPSEEK_MODEL_NAME"),
        _ => None,
    }
}

/// The model used when nothing else specifies one.
///
/// The plan decides it: Kimi's subscription endpoint serves `k3.2-flash` and
/// the platform `kimi-k3.2-flash`, and neither knows the other's ids, so an id
/// is not portable between the two doors. See [`crate::endpoints`].
#[must_use]
pub fn default_model(provider: &str, billing: Billing) -> Option<&'static str> {
    crate::endpoints::default_model(provider, billing)
}

/// What to tell the user of the models a session runs that their vendor has
/// announced the end of: `model` on `provider`, and the sub-agent pool's.
#[must_use]
pub fn retirement_notices(
    provider: &str,
    model: Option<&str>,
    pool: &crate::subagent_pool::SubagentConfig,
) -> Vec<String> {
    let pooled = pool.models.values().map(|entry| {
        let provider = entry.provider.as_deref().unwrap_or(provider);
        (provider, entry.model.as_str())
    });
    let mut notices: Vec<String> = Vec::new();
    for (provider, model) in model.map(|m| (provider, m)).into_iter().chain(pooled) {
        if provider != "kimi" {
            continue;
        }
        if let Some(retirement) = lm_bridge::providers::kimi::retirement(model) {
            let notice = format!(
                "Kimi retires {model} {}: use {}",
                retirement.when, retirement.replacement
            );
            if !notices.contains(&notice) {
                notices.push(notice);
            }
        }
    }
    notices
}

/// Resolve the provider exactly as the runtime does.
#[must_use]
pub fn resolve_provider(explicit: Option<&str>) -> String {
    resolve_provider_with(explicit, crate::endpoints::env_non_empty)
}

/// [`resolve_provider`], reading `RUSTA_PROVIDER` through `env`, injected
/// so tests need not mutate the process.
pub fn resolve_provider_with<F>(explicit: Option<&str>, env: F) -> String
where
    F: Fn(&str) -> Option<String>,
{
    explicit
        .map(str::to_string)
        .or_else(|| env("RUSTA_PROVIDER"))
        .unwrap_or_else(|| DEFAULT_PROVIDER.to_string())
}

/// Where a resolved model came from. `doctor` reports this; `main` only needs
/// the name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSource {
    /// `--model`, or `model` in the config file.
    Explicit(String),
    /// The provider's `*_MODEL_NAME` environment variable.
    Environment { var: &'static str, model: String },
    /// The compiled-in default for this provider.
    Default(String),
    /// The provider is not one we can build.
    UnknownProvider,
}

impl ModelSource {
    /// The model name, if one could be resolved.
    #[must_use]
    pub fn model(&self) -> Option<&str> {
        match self {
            Self::Explicit(m) | Self::Default(m) => Some(m),
            Self::Environment { model, .. } => Some(model),
            Self::UnknownProvider => None,
        }
    }
}

/// Resolve the model for `provider`, mirroring [`crate::provider_setup::build_provider_for`].
///
/// `explicit` is the already-merged `--model` / config value. `env` reads an
/// environment variable, injected so tests need not mutate the process.
pub fn resolve_model_with<F>(
    provider: &str,
    explicit: Option<&str>,
    billing: Billing,
    env: F,
) -> ModelSource
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(m) = explicit {
        return ModelSource::Explicit(m.to_string());
    }
    if let Some(var) = model_env_var(provider)
        && let Some(model) = env(var)
    {
        return ModelSource::Environment { var, model };
    }
    match default_model(provider, billing) {
        Some(m) => ModelSource::Default(m.to_string()),
        None => ModelSource::UnknownProvider,
    }
}

/// [`resolve_model_with`] reading the real process environment.
#[must_use]
pub fn resolve_model(provider: &str, explicit: Option<&str>, billing: Billing) -> ModelSource {
    resolve_model_with(provider, explicit, billing, crate::endpoints::env_non_empty)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn windows_read_naturally() {
        assert_eq!(format_window(1_048_576), "1M");
        assert_eq!(format_window(262_144), "256K");
        assert_eq!(format_window(128_000), "128K");
        assert_eq!(format_window(200_000), "200K");
        assert_eq!(format_window(202_752), "198K");
        assert_eq!(format_window(2_000_000), "2M");
        assert_eq!(format_window(8_191), "8K");
    }

    #[test]
    fn explicit_model_wins_over_environment_and_default() {
        let src = resolve_model_with("kimi", Some("custom"), Billing::default(), |_| {
            Some("from-env".into())
        });
        assert_eq!(src, ModelSource::Explicit("custom".into()));
        assert_eq!(src.model(), Some("custom"));
    }

    #[test]
    fn environment_wins_over_default() {
        let src = resolve_model_with("kimi", None, Billing::default(), |v| {
            (v == "KIMI_MODEL_NAME").then(|| "k3.1-pro".to_string())
        });
        assert_eq!(
            src,
            ModelSource::Environment {
                var: "KIMI_MODEL_NAME",
                model: "k3.1-pro".into()
            }
        );
    }

    /// The defaults: GLM-5.4 and Kimi K3.2 Flash on either billing, and
    /// DeepSeek V4.1-Flash.
    #[test]
    fn falls_back_to_the_recommended_provider_default() {
        assert_eq!(
            resolve_model_with("glm", None, Billing::Subscription, no_env),
            ModelSource::Default("glm-5.4".into())
        );
        assert_eq!(
            resolve_model_with("glm", None, Billing::Api, no_env),
            ModelSource::Default("glm-5.4".into())
        );
        assert_eq!(
            resolve_model_with("kimi", None, Billing::Subscription, no_env),
            ModelSource::Default("k3.2-flash".into())
        );
        assert_eq!(
            resolve_model_with("kimi", None, Billing::Api, no_env),
            ModelSource::Default("kimi-k3.2-flash".into())
        );
        assert_eq!(
            resolve_model_with("openai", None, Billing::default(), no_env),
            ModelSource::Default("gpt-4o-mini".into())
        );
        // DeepSeek is pay-as-you-go only; either billing value resolves to
        // the model DeepSeek recommends.
        assert_eq!(
            resolve_model_with("deepseek", None, Billing::default(), no_env),
            ModelSource::Default("deepseek-flash".into())
        );
        assert_eq!(
            resolve_model_with("deepseek", None, Billing::Api, no_env),
            ModelSource::Default("deepseek-flash".into())
        );
    }

    /// The deprecated model must not come back as a default.
    #[test]
    fn no_default_is_a_deprecated_model() {
        for billing in [Billing::Subscription, Billing::Api] {
            for p in VALID_PROVIDERS {
                assert_ne!(default_model(p, billing), Some("kimi-k2-0711-preview"));
                assert_ne!(default_model(p, billing), Some("glm-5.1"));
            }
        }
    }

    #[test]
    fn zai_is_an_alias_for_glm() {
        assert_eq!(model_env_var("zai"), model_env_var("glm"));
        assert_eq!(
            default_model("zai", Billing::default()),
            default_model("glm", Billing::default())
        );
    }

    #[test]
    fn unknown_provider_resolves_to_nothing() {
        let src = resolve_model_with("mock", None, Billing::default(), no_env);
        assert_eq!(src, ModelSource::UnknownProvider);
        assert_eq!(src.model(), None);
    }

    /// Every provider the runtime accepts must have a default model, and every
    /// provider with a default must be accepted. This is what keeps `doctor`
    /// from blessing a provider `build_provider_for` would reject.
    #[test]
    fn providers_match_dispatch() {
        for p in VALID_PROVIDERS {
            assert!(
                default_model(p, Billing::default()).is_some(),
                "`{p}` is accepted but has no default model"
            );
            assert!(
                model_env_var(p).is_some(),
                "`{p}` is accepted but has no model env var"
            );
        }
        for p in ["mock", "anthropic", ""] {
            assert!(
                !VALID_PROVIDERS.contains(&p),
                "`{p}` must not be accepted without dispatch support"
            );
            assert!(default_model(p, Billing::default()).is_none());
        }
    }

    #[test]
    fn default_provider_is_valid() {
        assert!(VALID_PROVIDERS.contains(&DEFAULT_PROVIDER));
    }

    /// A retiring model is named once with its replacement, the sub-agent
    /// pool's too; other providers' models never are.
    #[test]
    fn retiring_models_are_named_with_their_replacement() {
        use crate::subagent_pool::{SubagentConfig, SubagentModel};
        let mut pool = SubagentConfig::default();
        for (name, model, provider) in [
            ("same", "kimi-for-coding", None),
            ("old", "kimi-k2.7-code", Some("kimi")),
            ("gateway", "kimi-k2.6", Some("openai")),
        ] {
            pool.models.insert(
                name.to_string(),
                SubagentModel {
                    model: model.to_string(),
                    provider: provider.map(str::to_string),
                    ..SubagentModel::default()
                },
            );
        }
        assert_eq!(
            retirement_notices("kimi", Some("kimi-for-coding"), &pool),
            [
                "Kimi retires kimi-for-coding on January 12, 2027: use k3.2-flash",
                "Kimi retires kimi-k2.7-code by the end of December 2026: use kimi-k3.2-flash",
            ]
        );
        let none = SubagentConfig::default();
        assert!(retirement_notices("kimi", Some("k3.2-flash"), &none).is_empty());
        assert!(retirement_notices("openai", Some("kimi-k2.6"), &none).is_empty());
    }
}
